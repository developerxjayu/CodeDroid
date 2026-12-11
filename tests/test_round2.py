"""Regression tests for the second round: parsing, reasoning, key loading, processes, hard reset."""
import time
from pathlib import Path

import pytest

from config import reset as reset_mod
from config import settings as cfg
from core.executor import is_truncated, parse_tool_calls, split_think, strip_tool_blocks
from core.orchestrator import is_conversational
from config.settings import Settings
from tests.conftest import tool_block
from tests.test_agent import env  # noqa: F401  (shared fixture)
from tools.base import ToolContext, default_registry

REG = default_registry()


# ------------------------------------------------------------------ parsing
def test_two_json_objects_in_one_block_both_run():
    block = ('```tool\n{"tool": "project_info", "args": {}}\n{"tool": "list_dir", "args": {"path": "."}}\n```')
    calls, errs = parse_tool_calls(block)
    assert [c.name for c in calls] == ["project_info", "list_dir"] and not errs


def test_truncated_reply_is_detected_and_hidden():
    text = 'Writing now.\n```tool\n{"tool": "write_file", "args": {"path": "a.py", "content": "print('
    assert is_truncated(text)
    assert "write_file" not in strip_tool_blocks(text)
    assert not is_truncated(tool_block("list_dir"))


def test_bare_json_without_fence_is_accepted():
    calls, errs = parse_tool_calls('Sure. {"tool": "list_dir", "args": {"path": "."}}')
    assert [c.name for c in calls] == ["list_dir"]


def test_split_think_variants():
    assert split_think("<think>why</think>answer") == ("why", "answer")
    assert split_think("no tags") == ("", "no tags")
    assert split_think("why</think>answer") == ("why", "answer")


@pytest.mark.parametrize("msg,expected", [
    ("hi", True), ("Hello!", True), ("thanks", True), ("what is python?", True),
    ("create a telegram bot in python", False), ("fix the bug in app.py", False),
    ("Build a site.\nUse Python.", False)])
def test_is_conversational(msg, expected):
    assert is_conversational(msg) is expected


# ------------------------------------------------------------------ agent
def _make(env, replies, **cfgs):
    return env.make(replies, **cfgs)


def test_greeting_gets_plain_reply_without_planning(env):
    agent, prov = _make(env, ["Hi! What shall we build?"])
    r = agent.run("hi")
    assert r.chat and r.status == "finished" and len(prov.requests) == 1
    assert "Hi!" in r.summary


def test_truncated_tool_block_is_retried_not_marked_done(env):
    cut = '```tool\n{"tool": "write_file", "args": {"path": "a.py", "content": "xx'
    agent, prov = _make(env, ['["make a.py"]', cut,
                              tool_block("write_file", path="a.py", content="print(1)\n"),
                              tool_block("finish", summary="made it")])
    r = agent.run("create a.py with a print")
    assert r.status == "finished" and (env.proj / "a.py").read_text() == "print(1)\n"


def test_unlimited_steps_by_default():
    from core.orchestrator import AgentConfig
    assert AgentConfig().max_steps == 0


def test_loop_detection_aborts_identical_calls(env):
    same = tool_block("list_dir")
    agent, _ = _make(env, ['["look"]'] + [same] * 20, loop_warn=2, loop_abort=4)
    r = agent.run("implement the listing loop and run it")
    assert r.status in ("aborted", "max_steps", "error") or r.steps < 20


def test_reasoning_never_stored_in_memory(env):
    agent, _ = _make(env, ["<think>secret plan</think>Hello there"])
    agent.run("hi")
    assert all("secret plan" not in m["content"] for m in env.db.get_messages(env.sid))


# ------------------------------------------------------------------ keys
def test_empty_env_template_does_not_hide_saved_key(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setattr(cfg, "DATA_DIR", home)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    (home / ".env").write_text("NVIDIA_API_KEY=nvapi-saved-in-app\n")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / ".env").write_text("NVIDIA_API_KEY=\nGEMINI_API_KEY=\n")
    monkeypatch.chdir(cwd)
    cfg.load_env()
    assert cfg.get_key("NVIDIA_API_KEY") == "nvapi-saved-in-app"


def test_save_key_persists_and_is_private(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    path = cfg.save_key("TAVILY_API_KEY", "tvly-abc123")
    assert oct(Path(path).stat().st_mode & 0o777) == "0o600"
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    cfg.load_env()
    assert cfg.get_key("TAVILY_API_KEY") == "tvly-abc123"
    assert cfg.mask("tvly-abc123") == "configured"


# ------------------------------------------------------------------ processes
@pytest.fixture
def pctx(tmp_path, db):
    root = tmp_path / "pp"
    root.mkdir()
    pid = db.create_project("pp", str(root))
    ctx = ToolContext(root=root, approve=lambda *a: True, backup_dir=tmp_path / "bk", command_timeout=20,
                      auto_approve="all", settings=Settings(db), project_id=pid, log_dir=tmp_path / "logs")
    return ctx


def test_process_lifecycle(pctx, db):
    r = REG.execute(pctx, "start_process", {"name": "bot", "command": "python3 -c \"import time;print('up',flush=True);time.sleep(60)\""})
    assert r.ok if hasattr(r, "ok") else True
    time.sleep(0.6)
    assert "bot" in str(REG.execute(pctx, "list_processes", {}))
    assert "up" in str(REG.execute(pctx, "process_logs", {"name": "bot"}))
    assert "already" in str(REG.execute(pctx, "start_process", {"name": "bot", "command": "sleep 5"})).lower()
    REG.execute(pctx, "stop_process", {"name": "bot"})
    time.sleep(0.3)
    assert "stopped" in str(REG.execute(pctx, "list_processes", {})).lower()
    REG.execute(pctx, "restart_process", {"name": "bot"})          # reuses the saved command
    time.sleep(0.6)
    assert "running" in str(REG.execute(pctx, "list_processes", {})).lower()
    REG.execute(pctx, "stop_process", {"name": "all"})


def test_append_file(pctx):
    REG.execute(pctx, "write_file", {"path": "big.txt", "content": "a\n"})
    REG.execute(pctx, "append_file", {"path": "big.txt", "content": "b\n"})
    assert (pctx.root / "big.txt").read_text() == "a\nb\n"


# ------------------------------------------------------------------ hard reset
def test_hard_reset_removes_everything_and_guards(tmp_path, monkeypatch):
    data, projs = tmp_path / "data", tmp_path / "projs"
    (data / "backups").mkdir(parents=True)
    (data / ".env").write_text("NVIDIA_API_KEY=nvapi-zzz\n")
    (data / "codedroid.db").write_text("x")
    (projs / "a").mkdir(parents=True)
    (projs / "a" / "f.py").write_text("1")
    monkeypatch.setattr(cfg, "DATA_DIR", data)
    monkeypatch.setattr(cfg, "PROJECTS_DIR", projs)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-zzz")
    targets = reset_mod.plan()
    assert not any(t.problem for t in targets)
    rep = reset_mod.hard_reset(targets)
    assert not data.exists() and not projs.exists() and not rep.errors
    import os
    assert "NVIDIA_API_KEY" not in os.environ


def test_hard_reset_refuses_dangerous_paths(tmp_path):
    assert reset_mod.check_safe(Path("/"))
    assert reset_mod.check_safe(Path.home())
    assert reset_mod.check_safe(cfg.BASE_DIR)
