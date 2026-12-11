import os
import stat

import pytest

import config.settings as cfg
from config.settings import Settings, parse_env_file


def test_projects_crud(db):
    pid = db.create_project("demo", "/tmp/demo", "d")
    assert db.get_project("demo")["id"] == pid
    assert db.get_project(pid)["name"] == "demo"
    db.rename_project(pid, "demo2")
    assert db.get_project("demo2")
    with pytest.raises(Exception):
        db.create_project("demo2", "/x")  # unique name
    db.delete_project(pid)
    assert db.get_project("demo2") is None


def test_sessions_messages_resume(db):
    pid = db.create_project("p", "/p")
    sid = db.create_session(pid, "nvidia", "m")
    db.add_message(sid, "user", "hello")
    db.add_message(sid, "assistant", "hi")
    assert [m["role"] for m in db.get_messages(sid)] == ["user", "assistant"]
    assert db.latest_session(pid)["id"] == sid
    assert db.list_sessions()[0]["n_messages"] == 2
    assert len(db.get_messages(sid, limit=1)) == 1
    db.delete_session(sid)
    assert db.get_messages(sid) == []


def test_tasks_and_runs(db):
    sid = db.create_session(None, "gemini", "m")
    ids = db.replace_tasks(sid, None, ["a", "b"])
    db.update_task(ids[0], "done")
    assert [t["status"] for t in db.list_tasks(sid)] == ["done", "pending"]
    db.replace_tasks(sid, None, ["only"])
    assert len(db.list_tasks(sid)) == 1
    db.log_run(sid, 1, "tool", "read_file", {"path": "x"}, "out", True)
    assert db.list_runs(sid)[0]["name"] == "read_file"


def test_preferences_and_settings(db):
    s = Settings(db)
    assert s.get("provider") == "nvidia"           # default
    s.set("provider", "gemini")
    assert s.get("provider") == "gemini"
    assert s.get_int("agent.max_steps") == 0          # unlimited by default
    s.set("agent.max_steps", "abc")
    assert s.get_int("agent.max_steps", 7) == 7
    assert s.is_on("ui.animations")


def test_env_parser_and_loading(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# c\nNVIDIA_API_KEY="abc123"\nexport GEMINI_API_KEY=xyz # trailing\nBAD LINE\nTAVILY_API_KEY=\n')
    parsed = parse_env_file(f)
    assert parsed["NVIDIA_API_KEY"] == "abc123"
    assert parsed["GEMINI_API_KEY"] == "xyz"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    cfg.load_env()
    assert os.environ["NVIDIA_API_KEY"] == "abc123"
    assert os.environ["GEMINI_API_KEY"] == "from-env"   # real env wins over .env
    assert cfg.get_key("TAVILY_API_KEY") is None        # empty => unset


def test_save_key_is_private_and_masked(tmp_path):
    path = cfg.save_key("TAVILY_API_KEY", "tvly-secret-123456")
    assert os.environ["TAVILY_API_KEY"] == "tvly-secret-123456"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "secret" not in cfg.mask(os.environ["TAVILY_API_KEY"])
    with pytest.raises(ValueError):
        cfg.save_key("NOT_A_KEY", "x")
    with pytest.raises(ValueError):
        cfg.save_key("NVIDIA_API_KEY", "a\nb")
