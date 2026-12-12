"""NVIDIA NIM provider (OpenAI-compatible endpoint)."""
from __future__ import annotations

import json
from typing import Iterator

import re

from .base import (Message, Provider, ProviderError, Reasoning, Reply, StreamEnd, ToolCallEvent, TransientError,
                   make_call)

# Families NVIDIA documents as tool-capable. Anything else uses the text protocol.
_TOOL_MODELS = re.compile(r"llama-3\.[123]|llama-4|nemotron|mistral|mixtral|devstral|qwen2\.5|qwen3|gpt-oss|"
                          r"deepseek-v3|kimi|glm", re.I)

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

    def supports_tools(self, model: str) -> bool:
        return bool(_TOOL_MODELS.search(model))

    @staticmethod
    def convert_messages(messages: list[Message]) -> list[dict]:
        out = []
        for m in messages:
            if m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c.get("args") or {})}}
                    for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "name": m.get("name", ""),
                            "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def _payload(self, messages: list[Message], model: str, temperature: float,
                 max_tokens: int | None, stream: bool, tools: list | None = None) -> dict:
        p = {"model": model, "messages": self.convert_messages(messages), "temperature": temperature,
             "stream": stream}
        p["max_tokens"] = max_tokens or 4096
        if tools:
            p["tools"] = [{"type": "function", "function": t} for t in tools]
            p["tool_choice"] = "auto"
        return p

    def _complete_request(self, messages, model, temperature, max_tokens, tools=None) -> str:
        resp = self.http.post(f"{self.base_url}/chat/completions", headers=self._headers(),
                              json=self._payload(messages, model, temperature, max_tokens, False, tools),
                              timeout=self.timeout)
        self.check_response(resp)
        try:
            choice = resp.json()["choices"][0]
            msg = choice["message"]
            calls = [make_call(c.get("id"), c["function"]["name"], c["function"].get("arguments"))
                     for c in msg.get("tool_calls") or []]
            return Reply(msg.get("content") or "", calls, choice.get("finish_reason") or "")
        except (KeyError, IndexError, ValueError, TypeError, AttributeError) as e:
            raise ProviderError(f"Unexpected response shape from NVIDIA: {e}") from e

    def _stream_request(self, messages, model, temperature, max_tokens, tools=None) -> Iterator[str]:
        resp = self.http.post(f"{self.base_url}/chat/completions", headers=self._headers(),
                              json=self._payload(messages, model, temperature, max_tokens, True, tools),
                              timeout=self.timeout, stream=True)
        finished = False
        reason = ""
        pending: dict[int, dict] = {}       # tool calls arrive in fragments, keyed by index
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
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", len(pending))
                        slot = pending.setdefault(idx, {"id": "", "name": "", "args": ""})
                        fn = tc.get("function") or {}
                        slot["id"] = tc.get("id") or slot["id"]
                        slot["name"] = fn.get("name") or slot["name"]
                        args = fn.get("arguments")
                        slot["args"] += json.dumps(args) if isinstance(args, dict) else (args or "")
                    if choice.get("finish_reason"):
                        finished = True
                        reason = choice["finish_reason"]
            if not finished:
                # The connection closed cleanly but the model never signalled it was done:
                # the reply is cut short, so treat it like any other dropped connection.
                raise TransientError("The stream ended before the model finished (connection dropped?)")
            # Only a complete stream may run tools, so a retried request can never execute one twice.
            for _, slot in sorted(pending.items()):
                if slot["name"]:
                    yield ToolCallEvent(make_call(slot["id"], slot["name"], slot["args"]))
            yield StreamEnd(reason)
        finally:
            resp.close()
