"""Provider tests use mocked HTTP only; they prove request/response handling, NOT live API access."""
import json

import pytest
import requests

from config.settings import Settings
from providers import (AuthError, GeminiProvider, NvidiaProvider, ProviderError, ProviderManager,
                       RateLimitError)
from tests.conftest import FakeResp, FakeSession

MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


def sse(*chunks, done=True):
    lines = []
    for c in chunks:
        lines.append("data: " + json.dumps({"choices": [{"delta": {"content": c}}]}))
        lines.append("")
    if done:
        lines.append("data: [DONE]")
    return lines


def nv(session, **kw):
    return NvidiaProvider("nvapi-test", session=session, sleep=lambda s: None, **kw)


def gm(session, **kw):
    return GeminiProvider("gem-test", session=session, sleep=lambda s: None, **kw)


# ----------------------------------------------------------------- NVIDIA
def test_nvidia_streaming():
    s = FakeSession([FakeResp(lines=sse("Hel", "lo ", "world"))])
    tokens = []
    out = nv(s).chat(MSGS, "meta/x", stream=True, on_token=tokens.append)
    assert out == "Hello world" and tokens == ["Hel", "lo ", "world"]
    call = s.calls[0]
    assert call["url"].endswith("/chat/completions")
    assert call["headers"]["Authorization"] == "Bearer nvapi-test"
    assert call["json"]["stream"] is True and call["json"]["model"] == "meta/x"


def test_nvidia_non_streaming():
    s = FakeResp(body={"choices": [{"message": {"content": "answer"}}]})
    assert nv(FakeSession([s])).chat(MSGS, "m", stream=False) == "answer"


def test_nvidia_model_discovery():
    s = FakeSession([FakeResp(body={"data": [{"id": "b/model"}, {"id": "a/model"}, {"id": "a/model"}]})])
    assert nv(s).list_models() == ["a/model", "b/model"]
    assert s.calls[0]["url"].endswith("/models")


def test_nvidia_rate_limit_retries_then_succeeds():
    s = FakeSession([FakeResp(429, body={"detail": "slow down"}, headers={"Retry-After": "1"}),
                     FakeResp(lines=sse("ok"))])
    waits = []
    p = NvidiaProvider("k", session=s, sleep=waits.append)
    assert p.chat(MSGS, "m") == "ok"
    assert waits == [1.0] and len(s.calls) == 2


def test_nvidia_rate_limit_exhausted_raises_typed_error():
    s = FakeSession([FakeResp(429, body={"detail": "no"})] * 3)
    p = NvidiaProvider("k", session=s, max_retries=2, sleep=lambda x: None)
    with pytest.raises(RateLimitError):
        p.chat(MSGS, "m")
    assert len(s.calls) == 3


def test_nvidia_auth_error_not_retried():
    s = FakeSession([FakeResp(401, body={"detail": "bad key"})])
    with pytest.raises(AuthError):
        nv(s).chat(MSGS, "m")
    assert len(s.calls) == 1


def test_server_error_retried_then_clean_message():
    s = FakeSession([FakeResp(503, body={"detail": "down"})] * 4)
    with pytest.raises(ProviderError) as e:
        nv(s).chat(MSGS, "m")
    assert "503" in str(e.value) and "[retry]" not in str(e.value)
    assert len(s.calls) == 4


def test_network_error_retry_and_failure():
    s = FakeSession([requests.ConnectionError("boom"), FakeResp(lines=sse("fine"))])
    assert nv(s).chat(MSGS, "m") == "fine"
    s2 = FakeSession([requests.Timeout("t")] * 4)
    with pytest.raises(ProviderError, match="Network error"):
        nv(s2).chat(MSGS, "m")


class Broken(FakeResp):
    """Streams one chunk, then the connection dies with `exc`."""

    def __init__(self, exc=None, **kw):
        super().__init__(**kw)
        self.exc = exc or requests.ConnectionError("dropped")

    def iter_lines(self, decode_unicode=True):
        yield sse("partial", done=False)[0]
        raise self.exc


def test_midstream_failure_is_retried_and_partial_output_discarded():
    s = FakeSession([Broken(), FakeResp(lines=sse("full ", "answer"))])
    retries = []
    out = nv(s).chat(MSGS, "m", on_retry=lambda *a: retries.append(a))
    assert out == "full answer"                      # nothing from the failed attempt leaks in
    assert len(s.calls) == 2
    assert len(retries) == 1 and retries[0][:2] == (1, 3) and isinstance(retries[0][3], ProviderError)


def test_chunked_encoding_error_midstream_is_retried():
    # requests raises this (NOT a ConnectionError subclass) when the server cuts a chunked stream.
    s = FakeSession([Broken(requests.exceptions.ChunkedEncodingError("IncompleteRead")),
                     FakeResp(lines=sse("ok"))])
    assert nv(s).chat(MSGS, "m") == "ok" and len(s.calls) == 2


def test_stream_that_ends_without_finish_marker_is_retried():
    s = FakeSession([FakeResp(lines=sse("cut off", done=False)), FakeResp(lines=sse("complete"))])
    assert nv(s).chat(MSGS, "m") == "complete" and len(s.calls) == 2
    s2 = FakeSession([FakeResp(lines=sse("cut off", done=False))] * 4)
    with pytest.raises(ProviderError, match="ended before the model finished"):
        nv(s2).chat(MSGS, "m")
    assert len(s2.calls) == 4


def _raw_sse_response(body: str, encoding="ISO-8859-1"):
    """A real requests.Response as the adapter builds it for `text/event-stream` with no charset."""
    import io
    r = requests.Response()
    r.status_code = 200
    r.raw = io.BytesIO(body.encode("utf-8"))
    r.encoding = encoding
    return r


def test_utf8_streams_are_not_garbled_when_server_sends_no_charset():
    """Regression: requests defaults text/* to Latin-1, turning "I'll" (curly) into "Iâll"."""
    text = "I’ll — 日本語 ✓"
    nvidia = "data: " + json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]},
                                   ensure_ascii=False) + "\n\ndata: [DONE]\n\n"
    assert nv(FakeSession([_raw_sse_response(nvidia)])).chat(MSGS, "m") == text
    gemini = "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": text}]},
                                                    "finishReason": "STOP"}]}, ensure_ascii=False) + "\n\n"
    assert gm(FakeSession([_raw_sse_response(gemini)])).chat(MSGS, "m") == text


def test_finish_reason_alone_counts_as_finished():
    line = "data: " + json.dumps({"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]})
    s = FakeSession([FakeResp(lines=[line])])
    assert nv(s).chat(MSGS, "m") == "hi" and len(s.calls) == 1


def test_error_event_inside_stream_is_retried():
    err = "data: " + json.dumps({"error": {"message": "engine overloaded"}})
    s = FakeSession([FakeResp(lines=[err]), FakeResp(lines=sse("fine"))])
    assert nv(s).chat(MSGS, "m") == "fine" and len(s.calls) == 2


def test_max_retries_is_honoured_exactly():
    for n in (0, 1, 5):
        s = FakeSession([FakeResp(503, body={"detail": "down"})] * (n + 1))
        with pytest.raises(ProviderError):
            nv(s, max_retries=n).chat(MSGS, "m")
        assert len(s.calls) == n + 1


def test_permanent_errors_are_not_retried():
    s = FakeSession([FakeResp(400, body={"detail": "bad request"})])
    with pytest.raises(ProviderError, match="400"):
        nv(s).chat(MSGS, "m")
    assert len(s.calls) == 1
    s = FakeSession([requests.exceptions.MissingSchema("no scheme")])
    with pytest.raises(ProviderError, match="Invalid request"):
        nv(s).chat(MSGS, "m")
    assert len(s.calls) == 1


def test_missing_key_raises_auth_error_without_http():
    s = FakeSession()
    with pytest.raises(AuthError, match="NVIDIA_API_KEY"):
        NvidiaProvider(None, session=s).chat(MSGS, "m")
    assert s.calls == []


# ----------------------------------------------------------------- Gemini
def gsse(*chunks, finish=True):
    out = []
    for i, c in enumerate(chunks):
        cand = {"content": {"parts": [{"text": c}]}}
        if finish and i == len(chunks) - 1:
            cand["finishReason"] = "STOP"           # the real API always ends a stream with this
        out += ["data: " + json.dumps({"candidates": [cand]}), ""]
    return out


def test_gemini_streaming_and_key_in_header_not_url():
    s = FakeSession([FakeResp(lines=gsse("A", "B"))])
    got = []
    out = gm(s).chat(MSGS, "gemini-2.0-flash", on_token=got.append)
    assert out == "AB" and got == ["A", "B"]
    call = s.calls[0]
    assert call["url"].endswith("models/gemini-2.0-flash:streamGenerateContent")
    assert "gem-test" not in call["url"] and call["headers"]["x-goog-api-key"] == "gem-test"
    assert call["params"] == {"alt": "sse"}
    assert call["json"]["systemInstruction"]["parts"][0]["text"] == "sys"


def test_gemini_non_streaming_and_models_prefix():
    s = FakeSession([FakeResp(body={"candidates": [{"content": {"parts": [{"text": "x"}, {"text": "y"}]}}]})])
    assert gm(s).chat(MSGS, "models/gemini-2.5-pro", stream=False) == "xy"
    assert "models/models/" not in s.calls[0]["url"]


def test_gemini_model_listing_paginates_and_filters():
    s = FakeSession([
        FakeResp(body={"models": [{"name": "models/g-a", "supportedGenerationMethods": ["generateContent"]},
                                  {"name": "models/embed", "supportedGenerationMethods": ["embedContent"]}],
                       "nextPageToken": "t2"}),
        FakeResp(body={"models": [{"name": "models/g-b", "supportedGenerationMethods": ["generateContent"]}]}),
    ])
    assert gm(s).list_models() == ["g-a", "g-b"]
    assert s.calls[1]["params"]["pageToken"] == "t2"


def test_gemini_midstream_failures_are_retried():
    unavailable = "data: " + json.dumps({"error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}})
    s = FakeSession([FakeResp(lines=[unavailable]),                       # error event inside a 200 stream
                     FakeResp(lines=gsse("cut", finish=False)),           # stream closed early
                     FakeResp(lines=gsse("done"))])
    assert gm(s).chat(MSGS, "m") == "done" and len(s.calls) == 3
    quota = "data: " + json.dumps({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}})
    s = FakeSession([FakeResp(lines=[quota])] * 4)
    with pytest.raises(RateLimitError, match="quota"):
        gm(s).chat(MSGS, "m")
    assert len(s.calls) == 4


def test_gemini_message_conversion_alternates_roles():
    system, contents = GeminiProvider.convert_messages([
        {"role": "system", "content": "S"}, {"role": "user", "content": "a"}, {"role": "user", "content": "b"},
        {"role": "assistant", "content": "c"}, {"role": "user", "content": "d"}])
    assert system["parts"][0]["text"] == "S"
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[0]["parts"][0]["text"] == "a\n\nb"


def test_gemini_blocked_prompt_and_429_and_403():
    s = FakeSession([FakeResp(body={"promptFeedback": {"blockReason": "SAFETY"}})])
    with pytest.raises(ProviderError, match="SAFETY"):
        gm(s).chat(MSGS, "m", stream=False)
    s = FakeSession([FakeResp(429, body={"error": {"message": "quota"}})] * 4)
    with pytest.raises(RateLimitError, match="quota"):
        gm(s).chat(MSGS, "m", stream=False)
    s = FakeSession([FakeResp(403, body={"error": {"message": "API key not valid"}})])
    with pytest.raises(AuthError, match="not valid"):
        gm(s).chat(MSGS, "m", stream=False)


# ----------------------------------------------------------------- manager
def test_manager_selection_models_and_fallback(db):
    s = Settings(db)
    sessions = {"nvidia": FakeSession([FakeResp(body={"data": [{"id": "z/m"}]})]),
                "gemini": FakeSession([FakeResp(401, body={"error": {"message": "bad"}})])}
    keys = {"nvidia": "k", "gemini": "k"}
    classes = {"nvidia": NvidiaProvider, "gemini": GeminiProvider}
    mgr = ProviderManager(s, factory=lambda n: classes[n](keys[n], session=sessions[n], sleep=lambda x: None))

    assert mgr.current_name == "nvidia"
    models, warn = mgr.discover_models()
    assert models == ["z/m"] and warn is None
    mgr.set_provider("google")                       # alias
    assert mgr.current_name == "gemini"
    models, warn = mgr.discover_models()             # auth failure -> graceful fallback list
    assert models == GeminiProvider.fallback_models and "failed" in warn
    mgr.set_model("my-custom-model")
    assert mgr.current_model() == "my-custom-model"
    assert mgr.current_model("nvidia") == NvidiaProvider.default_model   # per-provider models
    with pytest.raises(ProviderError):
        mgr.set_provider("nope")
    with pytest.raises(ProviderError):
        mgr.set_model("  ")


def test_changing_retries_setting_applies_to_the_cached_provider(db, monkeypatch):
    """Regression: the provider is cached for the whole session, so editing
    Settings -> 'Retries after failures' used to leave its retry loop at the old value."""
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    settings = Settings(db)
    mgr = ProviderManager(settings)
    prov = mgr.get("nvidia")
    assert prov.max_retries == 3                       # default
    settings.set("agent.max_retries", "5")
    assert mgr.get("nvidia") is prov and prov.max_retries == 5
    prov._sleep = lambda s: None
    prov.http = FakeSession([FakeResp(503, body={"detail": "down"})] * 6)
    with pytest.raises(ProviderError):
        prov.chat(MSGS, "m")
    assert len(prov.http.calls) == 6                   # 1 try + 5 retries
    settings.set("agent.max_retries", "0")
    prov.http = FakeSession([FakeResp(503, body={"detail": "down"})])
    with pytest.raises(ProviderError):
        mgr.get("nvidia").chat(MSGS, "m")
    assert len(prov.http.calls) == 1


def test_base_url_override_from_env(db, monkeypatch):
    monkeypatch.setenv("NVIDIA_BASE_URL", "http://localhost:9999/v1/")
    mgr = ProviderManager(Settings(db))
    assert mgr.get("nvidia").base_url == "http://localhost:9999/v1"
    assert mgr.get("gemini").base_url.startswith("https://generativelanguage")
