"""Provider abstraction, error types and shared retry/backoff logic."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Callable, Iterator

import requests

Message = dict  # {"role": "system"|"user"|"assistant", "content": str}


class Reasoning(str):
    """A streamed chunk of the model's reasoning ("thinking"), as opposed to its answer."""


class ProviderError(Exception):
    """Generic provider failure."""


class AuthError(ProviderError):
    """Missing or rejected API key."""


class RateLimitError(ProviderError):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


class Provider(ABC):
    name: str = "base"
    label: str = "Base"
    key_env: str = ""
    supports_model_listing = True
    default_model = ""
    fallback_models: list[str] = []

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
                        temperature: float, max_tokens: int | None) -> Iterator[str]:
        """Yield text chunks for a streaming request (raises ProviderError on failure)."""

    @abstractmethod
    def _complete_request(self, messages: list[Message], model: str,
                          temperature: float, max_tokens: int | None) -> str:
        """Return full text for a non-streaming request."""

    def chat(self, messages: list[Message], model: str, stream: bool = True,
             on_token: Callable[[str], None] | None = None,
             temperature: float = 0.2, max_tokens: int | None = None,
             on_reasoning: Callable[[str], None] | None = None) -> str:
        """Send a chat request, retrying transient errors. Returns the answer text only.

        Reasoning chunks (if the model/provider streams them) go to `on_reasoning` and are
        never part of the returned text.
        """
        self.require_key()
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            emitted = False
            try:
                if stream:
                    parts: list[str] = []
                    for chunk in self._stream_request(messages, model, temperature, max_tokens):
                        if not chunk:
                            continue
                        emitted = True
                        if isinstance(chunk, Reasoning):
                            if on_reasoning:
                                on_reasoning(str(chunk))
                            continue
                        parts.append(chunk)
                        if on_token:
                            on_token(chunk)
                    return "".join(parts)
                text = self._complete_request(messages, model, temperature, max_tokens)
                if on_token and text:
                    on_token(text)
                return text
            except AuthError:
                raise
            except RateLimitError as e:
                last = e
                if emitted or attempt >= self.max_retries:
                    break
                self._sleep(min(e.retry_after if e.retry_after else 2 ** (attempt + 1), 30))
            except (requests.Timeout, requests.ConnectionError) as e:
                last = ProviderError(f"Network error: {e.__class__.__name__}: {e}")
                if emitted or attempt >= self.max_retries:
                    break
                self._sleep(min(2 ** attempt, 15))
            except ProviderError as e:
                last = e
                # Server-side (5xx) errors are flagged retryable by the message prefix.
                if emitted or attempt >= self.max_retries or not str(e).startswith("[retry]"):
                    break
                self._sleep(min(2 ** attempt, 15))
        if isinstance(last, RateLimitError):
            raise last
        if isinstance(last, ProviderError):
            raise ProviderError(str(last).removeprefix("[retry]").strip())
        raise ProviderError(str(last))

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
        if code >= 500:
            raise ProviderError(f"[retry]Server error ({code}): {detail}")
        raise ProviderError(f"API error ({code}): {detail}")
