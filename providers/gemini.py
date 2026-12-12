"""Google Gemini provider (Generative Language REST API)."""
from __future__ import annotations

import json
import re
from typing import Iterator

from .base import (Message, Provider, ProviderError, RateLimitError, Reasoning, Reply, StreamEnd, ToolCallEvent,
                   TransientError, make_call)

# Documented value for replaying a function call that Gemini did not produce itself (other provider/model).
SKIP_SIGNATURE = "skip_thought_signature_validator"

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider(Provider):
    name = "gemini"
    label = "Google Gemini"
    key_env = "GEMINI_API_KEY"
    default_model = "gemini-3.8-flash"
    fallback_models = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-pro-preview", "gemini-2.5-flash"]

    def __init__(self, *a, base_url: str = GEMINI_BASE, **kw):
        super().__init__(*a, **kw)
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> dict:
        # Key goes in a header, never in the URL, so it cannot leak into logs/tracebacks.
        return {"x-goog-api-key": self.api_key or "", "Content-Type": "application/json"}

    @staticmethod
    def _model_path(model: str) -> str:
        return model if model.startswith("models/") else f"models/{model}"

    def list_models(self) -> list[str]:
        self.require_key()
        out: list[str] = []
        token = None
        for _ in range(10):  # page guard
            params = {"pageSize": 100}
            if token:
                params["pageToken"] = token
            resp = self.http.get(f"{self.base_url}/models", headers=self._headers(),
                                 params=params, timeout=self.timeout)
            self.check_response(resp)
            try:
                body = resp.json()
            except ValueError as e:
                raise ProviderError("Invalid JSON from model listing") from e
            for m in body.get("models", []):
                if "generateContent" in m.get("supportedGenerationMethods", []):
                    out.append(m["name"].removeprefix("models/"))
            token = body.get("nextPageToken")
            if not token:
                break
        return sorted(set(out))

    def supports_tools(self, model: str) -> bool:
        name = model.removeprefix("models/")
        return name.startswith("gemini-") and not re.search(r"image|tts|embedding|audio|live", name)

    @staticmethod
    def convert_messages(messages: list[Message]) -> tuple[dict | None, list[dict]]:
        """OpenAI-style messages -> (systemInstruction, contents) with alternating roles."""
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        contents: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            role = "model" if m["role"] == "assistant" else "user"
            if m["role"] == "tool":
                parts = [{"functionResponse": {"name": m.get("name", ""), "id": m.get("tool_call_id", ""),
                                               "response": {"result": m["content"]}}}]
            else:
                parts = [{"text": m["content"]}] if m["content"] or not m.get("tool_calls") else []
                for i, c in enumerate(m.get("tool_calls") or []):
                    part = {"functionCall": {"name": c["name"], "args": c.get("args") or {}, "id": c["id"]}}
                    # Gemini 3 requires the signature back on the first call of each step, unchanged.
                    sig = c.get("signature") or (SKIP_SIGNATURE if i == 0 else None)
                    if sig:
                        part["thoughtSignature"] = sig
                    parts.append(part)
            if contents and contents[-1]["role"] == role:  # Gemini requires alternation
                last = contents[-1]["parts"]
                if len(parts) == 1 and "text" in parts[0] and last and set(last[-1]) == {"text"}:
                    last[-1]["text"] += "\n\n" + parts[0]["text"]
                else:
                    last.extend(parts)
            else:
                contents.append({"role": role, "parts": parts})
        if not contents:
            contents.append({"role": "user", "parts": [{"text": "Hello"}]})
        system = {"parts": [{"text": "\n\n".join(system_parts)}]} if system_parts else None
        return system, contents

    @staticmethod
    def supports_thoughts(model: str) -> bool:
        """Only the 2.5+/3 families accept thinkingConfig; others reject the field."""
        return bool(re.search(r"gemini-(2\.5|[3-9])", model))

    def _payload(self, messages, temperature, max_tokens, model: str = "", tools: list | None = None) -> dict:
        system, contents = self.convert_messages(messages)
        p: dict = {"contents": contents,
                   "generationConfig": {"temperature": temperature,
                                        "maxOutputTokens": max_tokens or 8192}}
        if self.supports_thoughts(model):
            p["generationConfig"]["thinkingConfig"] = {"includeThoughts": True}
        if system:
            p["systemInstruction"] = system
        if tools:
            decls = []
            for t in tools:
                decl = {"name": t["name"], "description": t["description"]}
                if t["parameters"]["properties"]:           # an empty object schema is rejected
                    decl["parameters"] = t["parameters"]
                decls.append(decl)
            p["tools"] = [{"functionDeclarations": decls}]
        return p

    @staticmethod
    def _extract_calls(obj: dict) -> list[dict]:
        cands = obj.get("candidates") or []
        parts = (cands[0].get("content") or {}).get("parts") or [] if cands else []
        return [make_call(p["functionCall"].get("id"), p["functionCall"].get("name", ""),
                          p["functionCall"].get("args"), p.get("thoughtSignature"))
                for p in parts if isinstance(p.get("functionCall"), dict)]

    @staticmethod
    def _raise_api_error(err) -> None:
        """Raise the right typed error for an `error` object (sent inside a 200 stream or body)."""
        msg = f"Gemini error: {err.get('message') if isinstance(err, dict) else err}"
        code = err.get("code") if isinstance(err, dict) else None
        status = str(err.get("status") or "") if isinstance(err, dict) else ""
        if code == 429 or status == "RESOURCE_EXHAUSTED":
            raise RateLimitError(msg)
        if (isinstance(code, int) and code >= 500) or status in ("UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED"):
            raise TransientError(msg)
        raise ProviderError(msg)

    @staticmethod
    def _extract_parts(obj: dict) -> list[tuple[bool, str]]:
        """[(is_thought, text)] for one response object."""
        if "error" in obj:
            GeminiProvider._raise_api_error(obj["error"])
        cands = obj.get("candidates") or []
        if not cands:
            fb = obj.get("promptFeedback", {})
            if fb.get("blockReason"):
                raise ProviderError(f"Gemini blocked the prompt: {fb['blockReason']}")
            return []
        parts = (cands[0].get("content") or {}).get("parts") or []
        return [(bool(p.get("thought")), p.get("text", "")) for p in parts if p.get("text")]

    @staticmethod
    def _extract_text(obj: dict) -> str:
        if "error" in obj:
            GeminiProvider._raise_api_error(obj["error"])
        cands = obj.get("candidates") or []
        if not cands:
            fb = obj.get("promptFeedback", {})
            if fb.get("blockReason"):
                raise ProviderError(f"Gemini blocked the prompt: {fb['blockReason']}")
            return ""
        parts = (cands[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))

    def _complete_request(self, messages, model, temperature, max_tokens, tools=None) -> str:
        url = f"{self.base_url}/{self._model_path(model)}:generateContent"
        resp = self.http.post(url, headers=self._headers(),
                              json=self._payload(messages, temperature, max_tokens, model, tools),
                              timeout=self.timeout)
        self.check_response(resp)
        try:
            obj = resp.json()
            cands = obj.get("candidates") or []
            reason = cands[0].get("finishReason", "") if cands else ""
            return Reply(self._extract_text(obj), self._extract_calls(obj), reason)
        except ValueError as e:
            raise ProviderError("Invalid JSON from Gemini") from e

    def _stream_request(self, messages, model, temperature, max_tokens, tools=None) -> Iterator[str]:
        url = f"{self.base_url}/{self._model_path(model)}:streamGenerateContent"
        resp = self.http.post(url, headers=self._headers(), params={"alt": "sse"},
                              json=self._payload(messages, temperature, max_tokens, model, tools),
                              timeout=self.timeout, stream=True)
        finished = False
        reason = ""
        calls: list[dict] = []
        try:
            self.check_response(resp)
            resp.encoding = "utf-8"   # SSE is UTF-8; without a charset requests assumes Latin-1
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[5:].strip()
                if not data:
                    continue
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                for is_thought, text in self._extract_parts(obj):
                    yield Reasoning(text) if is_thought else text
                calls.extend(self._extract_calls(obj))
                cands = obj.get("candidates") or []
                if cands and cands[0].get("finishReason"):
                    finished = True
                    reason = cands[0]["finishReason"]
            if not finished:
                # Clean close without a finishReason: the reply was cut short (connection dropped).
                raise TransientError("The stream ended before the model finished (connection dropped?)")
            for call in calls:
                yield ToolCallEvent(call)
            yield StreamEnd(reason)
        finally:
            resp.close()
