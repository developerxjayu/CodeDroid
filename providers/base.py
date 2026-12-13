"""Provider abstraction, error types and shared retry/backoff logic."""
from __future__ import annotations

import json
import re
import socket
import time
import uuid
from abc import ABC, abstractmethod
from typing import Callable, Iterator

import requests

Message = dict  # {"role": "system"|"user"|"assistant", "content": str}

# Called before each retry sleep: (attempt_number, max_retries, delay_seconds, error).
RetryHook = Callable[[int, int, float, Exception], None]

# Request-construction problems: retrying the identical request can never succeed.
_PERMANENT_HTTP_ERRORS = (requests.exceptions.InvalidURL, requests.exceptions.InvalidSchema,
                          requests.exceptions.MissingSchema, requests.exceptions.InvalidHeader,
                          requests.exceptions.URLRequired)

# Everything the network stack can raise mid-request or mid-stream
# (ChunkedEncodingError, ReadTimeout, SSLError, resets, ...). Worth retrying.
_NETWORK_ERRORS = (requests.RequestException, ConnectionError, TimeoutError, socket.timeout)


class Reasoning(str):
    """A streamed chunk of the model's reasoning ("thinking"), as opposed to its answer."""


# Only an explicit "this model cannot do tools" counts; a complaint about our history must surface as an error.
_NO_TOOLS = re.compile(r"(tool|function.?call)[^.]{0,60}(not (supported|enabled|available)|unsupported|requires --)|"
                       r"(does not|doesn't|not) support[^.]{0,40}(tool|function)|unsupported[^.]{0,30}(tool|function)")


class Reply(str):
    """The answer text, plus any native tool calls and why the model stopped.

    Each call is {"id", "name", "args", "error", "signature"}; 'error' is set when the arguments
    could not be decoded. A str subclass, so plain-text callers keep working.
    """

    tool_calls: list
    finish_reason: str

    def __new__(cls, text: str = "", tool_calls: list | None = None, finish_reason: str = ""):
        obj = super().__new__(cls, text)
        obj.tool_calls = tool_calls or []
        obj.finish_reason = finish_reason
        return obj


class StreamEnd:
    """Yielded by a stream to report the finish reason."""

    def __init__(self, reason: str):
        self.reason = reason


class ToolCallEvent:
    """A complete native tool call yielded by a stream."""

    def __init__(self, call: dict):
        self.call = call


def make_call(call_id: str, name: str, raw_args, signature: str | None = None) -> dict:
    args, error = {}, ""
    if isinstance(raw_args, dict):
        args = raw_args
    elif raw_args not in (None, ""):
        try:
            decoded = json.loads(raw_args, strict=False)
            if isinstance(decoded, dict):
                args = decoded
            else:
                error = "arguments must be a JSON object"
        except (TypeError, ValueError) as e:
            error = f"arguments are not valid JSON ({e})"
    return {"id": call_id or f"call_{uuid.uuid4().hex[:12]}", "name": name, "args": args, "error": error,
            "signature": signature}


class ProviderError(Exception):
    """Generic provider failure."""


class ContextLengthError(ProviderError):
    """The request did not fit the model's context window."""


class ToolsUnsupportedError(ProviderError):
    """This model or endpoint rejected native tool calling."""


class AuthError(ProviderError):
    """Missing or rejected API key."""


class RateLimitError(ProviderError):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


class TransientError(ProviderError):
    """Server-side or mid-stream failure that is worth retrying (5xx, error event in the stream,
    a stream that ended before the model finished)."""


class Provider(ABC):
    name: str = "base"
    label: str = "Base"
    key_env: str = ""
    supports_model_listing = True
    default_model = ""
    fallback_models: list[str] = []

    def supports_tools(self, model: str) -> bool:
        """Whether to *try* native tool calling with this model (a rejection still falls back to text)."""
        return False

    def __init__(self, api_key: str | None, session: requests.Session | None = None,
                 timeout: float = 90, max_retries: int = 3, sleep: Callable[[float], None] = time.sleep):
        self.api_key = api_key
        self.http = session or requests.Session()
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep

    # ------------------------------------------------------------ public API
    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def require_key(self) -> None:
        if not self.api_key:
            raise AuthError(f"{self.key_env} is not set. Add it to your environment or .env file.")

    @abstractmethod
    def list_models(self) -> list[str]:
        """Return model IDs from the provider API."""

    @abstractmethod
    def _stream_request(self, messages: list[Message], model: str,
                        temperature: float, max_tokens: int | None, tools: list | None = None) -> Iterator[str]:
        """Yield text chunks for a streaming request (raises ProviderError on failure)."""

    @abstractmethod
    def _complete_request(self, messages: list[Message], model: str,
                          temperature: float, max_tokens: int | None, tools: list | None = None) -> str:
        """Return full text for a non-streaming request."""

    def chat(self, messages: list[Message], model: str, stream: bool = True,
             on_token: Callable[[str], None] | None = None,
             temperature: float = 0.2, max_tokens: int | None = None,
             on_reasoning: Callable[[str], None] | None = None,
             on_retry: RetryHook | None = None, tools: list[dict] | None = None) -> str:
        """Send a chat request, retrying transient errors. Returns the answer text only.

        Reasoning chunks (if the model/provider streams them) go to `on_reasoning` and are
        never part of the returned text.

        A failure *after* output has started (dropped connection, error event, stream that ends
        early) restarts the whole request: partial text is discarded, never returned. `on_retry`
        is called before every restart so a caller that displayed streamed tokens can reset them.
        """
        self.require_key()
        retries = max(0, int(self.max_retries))
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                if stream:
                    parts: list[str] = []
                    calls: list[dict] = []
                    reason = ""
                    for chunk in self._stream_request(messages, model, temperature, max_tokens, tools):
                        if isinstance(chunk, ToolCallEvent):
                            calls.append(chunk.call)
                            continue
                        if isinstance(chunk, StreamEnd):
                            reason = chunk.reason
                            continue
                        if not chunk:
                            continue
                        if isinstance(chunk, Reasoning):
                            if on_reasoning:
                                on_reasoning(str(chunk))
                            continue
                        parts.append(chunk)
                        if on_token:
                            on_token(chunk)
                    return Reply("".join(parts), calls, reason)
                text = self._complete_request(messages, model, temperature, max_tokens, tools)
                if on_token and text:
                    on_token(text)
                return text
            except AuthError:
                raise
            except _PERMANENT_HTTP_ERRORS as e:
                raise ProviderError(f"Invalid request configuration: {e}") from e
            except RateLimitError as e:
                last = e
                delay = min(e.retry_after if e.retry_after else 2 ** (attempt + 1), 60)
            except TransientError as e:
                last = e
                delay = min(2 ** attempt, 15)
            except ProviderError:
                raise  # permanent (bad request, blocked prompt, ...): retrying cannot help
            except _NETWORK_ERRORS as e:
                last = ProviderError(f"Network error: {e.__class__.__name__}: {e}")
                delay = min(2 ** attempt, 15)
            if attempt >= retries:
                break
            if on_retry:
                on_retry(attempt + 1, retries, delay, last)
            self._sleep(delay)
        if isinstance(last, RateLimitError):
            raise last
        note = f" (gave up after {retries} retr{'y' if retries == 1 else 'ies'})" if retries else ""
        raise ProviderError(f"{last}{note}") from last

    # ------------------------------------------------------------ helpers
    @staticmethod
    def check_response(resp: requests.Response) -> None:
        """Translate HTTP failures into typed provider errors."""
        if resp.status_code < 400:
            return
        try:
            body = resp.json()
            detail = (body.get("error", {}).get("message") if isinstance(body.get("error"), dict)
                      else body.get("detail") or body.get("message") or str(body))
        except Exception:
            detail = (resp.text or "")[:300]
        detail = str(detail)[:400]
        code = resp.status_code
        if code in (401, 403):
            raise AuthError(f"Authentication failed ({code}): {detail}")
        if code == 429:
            ra = resp.headers.get("Retry-After")
            try:
                ra_f = float(ra) if ra else None
            except ValueError:
                ra_f = None
            raise RateLimitError(f"Rate limited (429): {detail}", ra_f)
        if code >= 500 or code in (408, 425):
            raise TransientError(f"Server error ({code}): {detail}")
        low = detail.lower()
        if code in (400, 413, 422) and re.search(r"context.{0,20}(length|window)|maximum context|too many tokens|"
                                                 r"token count.*exceeds|input.*too long|reduce the length", low):
            raise ContextLengthError(f"Request too long ({code}): {detail}")
        if code in (400, 404, 422, 501) and _NO_TOOLS.search(low):
            raise ToolsUnsupportedError(f"Tool calling rejected ({code}): {detail}")
        if code == 404:
            detail += " (the model may be retired or unavailable to your key; pick another with /model)"
        raise ProviderError(f"API error ({code}): {detail}")
