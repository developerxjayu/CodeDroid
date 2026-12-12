import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from database.db import Database  # noqa: E402


@pytest.fixture(autouse=True)
def isolate_env(tmp_path, monkeypatch):
    """Keep tests away from real keys, home dirs and the network."""
    for k in ("NVIDIA_API_KEY", "GEMINI_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CODEDROID_HOME", str(tmp_path / "home"))
    import config.settings as cfg
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path / "home")
    monkeypatch.setattr(cfg, "BACKUP_DIR", tmp_path / "home" / "backups")
    monkeypatch.setattr(cfg, "PROJECTS_DIR", tmp_path / "projects")
    import interface.app as app_mod
    import interface.runner as runner_mod
    monkeypatch.setattr(app_mod, "DATA_DIR", tmp_path / "home")
    monkeypatch.setattr(app_mod, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(runner_mod, "BACKUP_DIR", tmp_path / "home" / "backups")


@pytest.fixture
def db():
    d = Database(":memory:")
    yield d
    d.close()


class FakeResp:
    def __init__(self, status=200, body=None, lines=None, headers=None, text=None):
        self.status_code = status
        self._body = body
        self._lines = lines or []
        self.headers = headers or {}
        self.text = text if text is not None else (json.dumps(body) if body is not None else "")
        self.closed = False

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body

    def iter_lines(self, decode_unicode=True):
        yield from self._lines

    def close(self):
        self.closed = True


class FakeSession:
    """Queues responses and records every request for assertions."""

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def _next(self, method, url, kw):
        self.calls.append({"method": method, "url": url, **kw})
        if not self.responses:
            raise AssertionError(f"Unexpected {method} {url}")
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def get(self, url, **kw):
        return self._next("GET", url, kw)

    def post(self, url, **kw):
        return self._next("POST", url, kw)


@pytest.fixture
def FakeRespCls():
    return FakeResp


class ScriptedProvider:
    """Stand-in provider that returns scripted replies (no network)."""
    name = "nvidia"
    label = "Scripted"
    key_env = "NVIDIA_API_KEY"
    default_model = "fake-model"
    fallback_models = ["fake-model", "fake-2"]
    configured = True

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def list_models(self):
        return ["fake-model", "fake-2", "other/model-3"]

    def chat(self, messages, model, stream=True, on_token=None, temperature=0.2, max_tokens=None, on_reasoning=None,
             on_retry=None):
        self.requests.append(messages)
        if not self.replies:
            return "No more scripted replies."
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        if on_token:
            for i in range(0, len(r), 20):
                on_token(r[i:i + 20])
        return r


def tool_block(tool, **args):
    return "```tool\n" + json.dumps({"tool": tool, "args": args}) + "\n```"
