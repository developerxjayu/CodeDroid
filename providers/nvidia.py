"""NVIDIA NIM provider (OpenAI-compatible endpoint)."""
from __future__ import annotations

import json
from typing import Iterator

from .base import Message, Provider, ProviderError, Reasoning, TransientError

NVIDIA_BASE = "https://integrate.api.nvidia.com/v1"


class NvidiaProvider(Provider):
    name = "nvidia"
    label = "NVIDIA NIM"
    key_env = "NVIDIA_API_KEY"
    default_model = "meta/llama-3.1-70b-instruct"
    fallback_models = [
        "meta/llama-3.1-70b-instruct",
        "meta/llama-3.3-70b-instruct",
        "nvidia/llama-3.1-nemotron-70b-instruct",
        "qwen/qwen2.5-coder-32b-instruct",
        "deepseek-ai/deepseek-r1",
        "mistralai/mistral-large-2-instruct",
    ]

    def __init__(self, *a, base_url: str = NVIDIA_BASE, **kw):
        super().__init__(*a, **kw)
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                "Accept": "application/json"}

    def list_models(self) -> list[str]:
        self.require_key()
        resp = self.http.get(f"{self.base_url}/models", headers=self._headers(), timeout=self.timeout)
        self.check_response(resp)
        try:
            data = resp.json().get("data", [])
        except ValueError as e:
            raise ProviderError("Invalid JSON from model listing") from e
        return sorted({m["id"] for m in data if isinstance(m, dict) and m.get("id")})

    def _payload(self, messages: list[Message], model: str, temperature: float,
                 max_tokens: int | None, stream: bool) -> dict:
        p = {"model": model, "messages": messages, "temperature": temperature, "stream": stream}
        p["max_tokens"] = max_tokens or 4096
        return p

    def _complete_request(self, messages, model, temperature, max_tokens) -> str:
        resp = self.http.post(f"{self.base_url}/chat/completions", headers=self._headers(),
                              json=self._payload(messages, model, temperature, max_tokens, False),
                              timeout=self.timeout)
        self.check_response(resp)
        try:
            return resp.json()["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, ValueError, TypeError) as e:
            raise ProviderError(f"Unexpected response shape from NVIDIA: {e}") from e

    def _stream_request(self, messages, model, temperature, max_tokens) -> Iterator[str]:
        resp = self.http.post(f"{self.base_url}/chat/completions", headers=self._headers(),
                              json=self._payload(messages, model, temperature, max_tokens, True),
                              timeout=self.timeout, stream=True)
        finished = False
        try:
            self.check_response(resp)
            resp.encoding = "utf-8"   # SSE is UTF-8; without a charset requests assumes Latin-1 ("Iâll")
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                line = raw.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    finished = True
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if isinstance(obj, dict) and "error" in obj:
                    err = obj["error"]
                    raise TransientError(f"Stream error: {err.get('message') if isinstance(err, dict) else err}")
                for choice in obj.get("choices", []):
                    delta = choice.get("delta") or {}
                    think = delta.get("reasoning_content") or delta.get("reasoning")
                    if think:
                        yield Reasoning(think)
                    text = delta.get("content")
                    if text:
                        yield text
                    if choice.get("finish_reason"):
                        finished = True
            if not finished:
                # The connection closed cleanly but the model never signalled it was done:
                # the reply is cut short, so treat it like any other dropped connection.
                raise TransientError("The stream ended before the model finished (connection dropped?)")
        finally:
            resp.close()
