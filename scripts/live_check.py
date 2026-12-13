#!/usr/bin/env python3
"""Real end-to-end check against NVIDIA / Gemini with YOUR saved keys.

    python scripts/live_check.py                # every provider that has a key
    python scripts/live_check.py gemini         # just one
    python scripts/live_check.py nvidia --model meta/llama-3.3-70b-instruct

It replays the "reads four files, never writes app.js" scenario in a throwaway folder with a throwaway
database: your projects, history and settings are not touched. It costs a few API calls. The report it
prints contains no keys and can be pasted as is.
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings as cfg                                   # noqa: E402
from core.orchestrator import Agent, AgentConfig                     # noqa: E402
from database.db import Database                                     # noqa: E402
from providers.manager import PROVIDER_CLASSES                       # noqa: E402
from tools.base import ToolContext, default_registry                 # noqa: E402
from tools.security import Redactor                                  # noqa: E402

REQUEST = ("Create app.js: import from relay.js, audio.js and session.js, and wire the #start button in "
           "index.html so that clicking it opens a session, connects the relay and plays the beep. "
           "Then check the syntax.")


def _module(name: str, body: str) -> str:
    filler = "".join(f"// {name} note {i}: keep the public API stable.\n" for i in range(120))
    return filler + body


FILES = {
    "relay.js": _module("relay", "export function connectRelay(sessionId) {\n  return { sessionId, open: true };\n}\n"),
    "audio.js": _module("audio", "export function playBeep() {\n  return 'beep';\n}\n"),
    "session.js": _module("session", "export function openSession() {\n  return 'session-' + Date.now();\n}\n"),
    "index.html": '<!doctype html>\n<button id="start">Start</button>\n<script type="module" src="app.js"></script>\n',
    "package.json": '{"type": "module"}\n',
}


def saved_setting(key: str) -> str:
    """Read one of your settings without opening the database for writing."""
    if not cfg.DB_PATH.exists():
        return ""
    try:
        con = sqlite3.connect(f"file:{cfg.DB_PATH}?mode=ro", uri=True)
        row = con.execute("SELECT value FROM preferences WHERE key=?", (key,)).fetchone()
        con.close()
        return row[0] if row else ""
    except sqlite3.Error:
        return ""


def approve(kind: str, summary: str, detail: str = "") -> bool:
    if kind == "edit":                       # edits can only land in the throwaway folder
        return True
    try:
        return input(f"\n  Allow? [{kind}] {summary}  (y/N) ").strip().lower() == "y"
    except (EOFError, KeyboardInterrupt):
        return False


def check(name: str, model: str, base_url: str | None = None) -> bool:
    cls = PROVIDER_CLASSES[name]
    key = cfg.get_key(cls.key_env)
    if not key:
        print(f"\n== {name}: skipped, {cls.key_env} is not set")
        return True
    root = Path(tempfile.mkdtemp(prefix="codedroid-check-"))
    proj = root / "project"
    proj.mkdir()
    for fname, text in FILES.items():
        (proj / fname).write_text(text, encoding="utf-8")
    db = Database(root / "check.db")
    redact = Redactor(proj)
    log: list[str] = []
    reads = unchanged = 0

    def event(kind: str, data: dict):
        nonlocal reads, unchanged
        if kind == "tool_call":
            args = data["args"]
            log.append(f"call {data['name']} {args.get('path') or args.get('command') or ''}"[:120])
            reads += data["name"] == "read_file"
            print("  ·", log[-1])
        elif kind == "tool_result":
            unchanged += "is UNCHANGED since" in data["output"]
            if not data["ok"]:
                log.append("  failed: " + data["output"][:200].replace("\n", " "))
        elif kind in ("warning", "error", "retry"):
            log.append(f"{kind}: {str(data.get('text') or data.get('error'))[:300]}")
            print("  !", redact(log[-1]))

    try:
        provider = cls(key, **({"base_url": base_url} if base_url else {}))
        pid = db.create_project("check", str(proj))
        sid = db.create_session(pid, name, model)
        ctx = ToolContext(root=proj, approve=approve, backup_dir=root / "backups", auto_approve="edits")
        agent = Agent(db=db, provider=provider, model=model, registry=default_registry(), ctx=ctx,
                      session_id=sid, project_id=pid, on_event=event,
                      config=AgentConfig(max_steps=20, max_minutes=8))
        native_wanted = agent.native
        print(f"\n== {name}: {model} (tool calling: {'native' if native_wanted else 'text'})")
        result = agent.run(REQUEST)
        app = proj / "app.js"
        syntax = "not checked (node is not installed)"
        if app.exists() and shutil.which("node"):
            p = subprocess.run(["node", "--check", str(app)], capture_output=True, text=True, timeout=30)
            syntax = "ok" if p.returncode == 0 else p.stderr.strip()[:300]
        text = app.read_text(errors="replace") if app.exists() else ""
        wired = all(word in text for word in ("relay.js", "audio.js", "session.js", "start"))
        passed = result.status == "finished" and wired and (syntax == "ok" or syntax.startswith("not checked"))
        rows = [f"---- report: {name} / {model} ----",
                f"verdict: {'PASS' if passed else 'FAIL'}",
                f"status: {result.status}   outcome: {result.outcome or '-'}   tasks: {result.tasks_done}/{result.tasks_total}",
                f"steps: {result.steps}   tool calls: {result.tool_calls}   failures: {result.failures}",
                f"reads: {reads}   unchanged re-reads not resent: {unchanged}",
                f"tool calling: {'native' if agent.native else 'text'}"
                + ("  (fell back from native)" if native_wanted and not agent.native else ""),
                f"app.js written: {app.exists()}   imports all modules: {wired}   syntax: {syntax}",
                f"summary: {result.summary[:600]}", "log:", *log[-30:], "---- end ----"]
        print(redact("\n".join(rows)))
        return passed
    except Exception as e:                   # the report matters more than a clean traceback
        print(redact(f"---- report: {name} / {model} ----\nverdict: CRASH {e.__class__.__name__}: {e}\n---- end ----"))
        return False
    finally:
        db.close()
        shutil.rmtree(root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live check of the CodeDroid agent with your saved API keys.")
    ap.add_argument("provider", nargs="?", choices=sorted(PROVIDER_CLASSES))
    ap.add_argument("--model", help="model ID (needs a provider)")
    a = ap.parse_args(argv)
    if a.model and not a.provider:
        ap.error("--model needs a provider, e.g. live_check.py gemini --model ...")
    cfg.load_env()
    results = []
    for name in [a.provider] if a.provider else sorted(PROVIDER_CLASSES):
        model = a.model or saved_setting(f"model.{name}") or PROVIDER_CLASSES[name].default_model
        results.append(check(name, model))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
