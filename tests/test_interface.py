"""Drives every menu option and slash command through a scripted UI (no TTY, no network)."""
import io

import pytest
from rich.console import Console

import interface.app as app_mod
from config.settings import Settings
from interface.app import MAIN_MENU, SLASH_COMMANDS, CodeDroidApp
from interface.theme import RICH_THEME
from interface.ui import UI, strip_tool_blocks
from providers import ProviderManager
from tests.conftest import ScriptedProvider, tool_block
from tools import web as webtool

EXIT = len(MAIN_MENU) - 1


class ScriptedUI(UI):
    """Answers select/ask/confirm from a queue; fails loudly if the script runs dry."""

    def __init__(self, answers=()):
        super().__init__(Console(file=io.StringIO(), width=100, theme=RICH_THEME, highlight=False), interactive=False)
        self.answers = list(answers)
        self.log = []

    def feed(self, *a):
        self.answers.extend(a)

    def _pop(self, what):
        if not self.answers:
            raise AssertionError(f"script exhausted at {what}")
        return self.answers.pop(0)

    def select(self, title, options, default=0, cancel_value=None, footer="", **kw):
        self.log.append(title)
        ans = self._pop(f"select {title!r}")
        labels = [o[0] if isinstance(o, tuple) else o for o in options]
        if ans == "CANCEL":
            return cancel_value
        if isinstance(ans, int):
            assert 0 <= ans < len(labels), f"{ans} out of range for {title}"
            return ans
        for i, l in enumerate(labels):
            if l.lower().startswith(ans.lower()):
                return i
        raise AssertionError(f"no option {ans!r} in {labels} for {title}")

    def ask(self, message, default="", secret=False):
        self.log.append(message)
        v = self._pop(f"ask {message!r}")
        return default if v == "" else v

    def confirm(self, question, default=False):
        self.log.append(question)
        return bool(self._pop(f"confirm {question!r}"))

    def pause(self, msg=""):
        pass

    def approve(self, kind, summary, detail="", allow_session=True):
        return "yes"

    def text(self):
        return self.console.file.getvalue()


@pytest.fixture
def make_app(db, monkeypatch):
    def _make(answers=(), replies=(), configured=True):
        ui = ScriptedUI(answers)
        provs = []

        def factory(name):
            p = ScriptedProvider(list(replies))
            p.name, p.label, p.configured = name, name.capitalize(), configured
            provs.append(p)
            return p

        mgr = ProviderManager(Settings(db), factory=factory)
        app = CodeDroidApp(db, ui=ui, providers=mgr, boot_animation=False)
        app.test_provs = provs
        return app, ui
    return _make


def run_menu(app):
    app.run()


# ----------------------------------------------------------------- main menu
def test_main_menu_has_all_11_entries_and_exit_works(make_app):
    assert [m[0] for m in MAIN_MENU] == [
        "New Coding Session", "Create Project", "Open Project", "Select AI Provider", "Select AI Model",
        "Web Research", "Project Manager", "Conversation History", "Settings", "Help", "Exit"]
    app, ui = make_app([EXIT, True])
    run_menu(app)
    assert "Goodbye" in ui.text()
    app, ui = make_app([EXIT, False, "CANCEL", True])     # decline exit once, then Esc -> exit prompt -> yes
    run_menu(app)
    assert "Goodbye" in ui.text()


def test_2_create_project_creates_dir_db_and_git(make_app, db, tmp_path):
    app, ui = make_app([1, "My Cool App!", "a demo", EXIT, True])
    run_menu(app)
    p = db.get_project("My-Cool-App")
    assert p and p["description"] == "a demo"
    assert (tmp_path / "projects" / "My-Cool-App").is_dir()
    assert (tmp_path / "projects" / "My-Cool-App" / ".git").exists()
    assert app.project["name"] == "My-Cool-App"
    # duplicate rejected
    app2, ui2 = make_app([1, "My Cool App!", EXIT, True])
    run_menu(app2)
    assert "already exists" in ui2.text()


def test_3_open_project_and_empty_state(make_app, db, tmp_path):
    app, ui = make_app([2, False, EXIT, True])         # no projects -> decline create
    run_menu(app)
    assert "No projects yet" in ui.text()
    pid = db.create_project("alpha", str(tmp_path / "alpha"))
    db.create_project("beta", str(tmp_path / "beta"))
    app, ui = make_app([2, "beta", EXIT, True])        # no sessions yet -> just opens
    run_menu(app)
    assert app.project["name"] == "beta" and (tmp_path / "beta").is_dir()


def test_4_select_provider_switches_and_persists(make_app):
    app, ui = make_app([3, "gemini", EXIT, True])
    run_menu(app)
    assert app.providers.current_name == "gemini"
    assert app.settings.get("provider") == "gemini"
    app, ui = make_app([3, 0, EXIT, True], configured=False)
    run_menu(app)
    assert "is not set" in ui.text()


def test_5_select_model_discovered_manual_and_unconfigured(make_app):
    app, ui = make_app([4, EXIT, True])
    seen = {}

    def pick(title, opts, threshold=15):
        seen["opts"] = opts
        return "other/model-3"
    app.ui.filter_select = pick
    run_menu(app)
    assert app.providers.current_model() == "other/model-3"
    assert "fake-model" in seen["opts"] and seen["opts"][-1].startswith("✎")   # discovered list + manual entry
    app, ui = make_app([4, "acme/custom-1", EXIT, True])
    app.ui.filter_select = lambda title, opts, threshold=15: opts[-1]          # choose manual entry
    run_menu(app)
    assert app.providers.current_model() == "acme/custom-1"
    app, ui = make_app([4, EXIT, True], configured=False)
    app.ui.filter_select = lambda title, opts, threshold=15: None
    run_menu(app)
    assert "showing suggested models" in ui.text()


def test_6_web_research_search_read_summarise(make_app, monkeypatch):
    results = [{"title": "Doc [1]", "url": "http://x/doc", "snippet": "snip [brackets]"}]
    monkeypatch.setattr(webtool, "search", lambda ctx, q, n=5: (results, "tavily"))
    monkeypatch.setattr(webtool, "web_fetch", lambda ctx, a: "PAGE BODY")
    app, ui = make_app([5, "python asyncio", "Summarise", "Read a result", 0, "New search", "", EXIT, True],
                       replies=["Summary with [1]."])
    run_menu(app)
    out = ui.text()
    assert "via tavily" in out and "Summary with" in out and "PAGE BODY" in out and "snip [brackets]" in out


def test_6_web_research_failure_is_reported(make_app, monkeypatch):
    def boom(ctx, q, n=5):
        raise RuntimeError("search offline")
    monkeypatch.setattr(webtool, "search", boom)
    app, ui = make_app([5, "q", "", EXIT, True])
    run_menu(app)
    assert "search offline" in ui.text()


def test_7_project_manager_every_option(make_app, db, tmp_path):
    root = tmp_path / "pm"
    root.mkdir()
    (root / "main.py").write_text("print(1)")
    (root / "test_main.py").write_text("def test_x():\n    assert True\n")
    db.create_project("pm", str(root), "managed")
    app, ui = make_app([6, "CANCEL", EXIT, True])                       # Esc leaves the manager
    run_menu(app)
    app, ui = make_app([6, 0, "CANCEL", EXIT, True])                      # project-bound action w/o project
    run_menu(app)
    assert "Open a project first" in ui.text()
    app, ui = make_app([6, "Project info", "All projects", "Plan & task", "Git status", "Run tests",
                        "Rename", "pm-renamed", "CANCEL", EXIT, True])
    app.project = db.get_project("pm")
    run_menu(app)
    out = ui.text()
    assert "managed" in out and "Python (2)" in out
    assert "Projects" in out and "No active session" in out and "TESTS PASSED" in out and "git_status" in out
    assert app.project["name"] == "pm-renamed" and db.get_project("pm-renamed")


def test_7_project_manager_remove_and_delete_files(make_app, db, tmp_path):
    root = tmp_path / "gone"
    root.mkdir()
    (root / "f.txt").write_text("data")
    db.create_project("gone", str(root))
    app, ui = make_app([6, "Remove from list", True, "CANCEL", EXIT, True])
    app.project = db.get_project("gone")
    run_menu(app)
    assert db.get_project("gone") is None and root.exists()            # record only
    db.create_project("gone2", str(root))
    app, ui = make_app([6, "Delete project files", True, "WRONG", "CANCEL", EXIT, True])
    app.project = db.get_project("gone2")
    run_menu(app)
    assert root.exists() and "Nothing deleted" in ui.text()            # name mismatch protects
    app, ui = make_app([6, "Delete project files", True, "gone2", "CANCEL", EXIT, True])
    app.project = db.get_project("gone2")
    run_menu(app)
    assert not root.exists() and db.get_project("gone2") is None
    assert list((tmp_path / "home" / "backups").glob("deleted-project-gone2-*/f.txt"))


def test_8_history_resume_view_delete(make_app, db, tmp_path):
    app, ui = make_app([7, EXIT, True])
    run_menu(app)
    assert "No conversations yet" in ui.text()
    pid = db.create_project("h", str(tmp_path / "h"))
    sid = db.create_session(pid, "nvidia", "m", "old chat")
    db.add_message(sid, "user", "build a thing")
    db.add_message(sid, "assistant", "sure\n" + tool_block("list_dir"))
    db.log_run(sid, 1, "tool", "list_dir", {}, "files", True)
    app, ui = make_app([7, 0, "View transcript", 0, "View agent actions", 0, "Back", "CANCEL", EXIT, True])
    run_menu(app)
    out = ui.text()
    assert "build a thing" in out and "tool call(s)" in out and "list_dir" in out
    app, ui = make_app([7, 0, "Delete", True, EXIT, True])
    run_menu(app)
    assert db.list_sessions() == []
    # resume: enters chat with transcript shown, "/exit" returns to the menu
    sid = db.create_session(pid, "nvidia", "m", "resumable")
    db.add_message(sid, "user", "earlier request")
    app, ui = make_app([7, 0, "Resume", EXIT, True])
    lines = iter(["/menu"])
    app._read_input = lambda session: next(lines)
    run_menu(app)
    assert "Resumed" in ui.text() and "earlier request" in ui.text()
    assert app.project["name"] == "h"


def test_9_settings_every_kind_and_api_keys(make_app, db):
    app, ui = make_app([
        8, "Auto-approve", "edits", "Max steps", "40", "Max steps", "unlimited", "Max steps", "abc",
        "Max steps", "10000000000000000", "Animations", "off",
        "API keys", "NVIDIA_API_KEY", "nvapi-supersecret-9999", "CANCEL", "CANCEL", EXIT, True])
    run_menu(app)
    assert app.settings.get("agent.auto_approve") == "edits"
    assert app.settings.get("agent.max_steps") == "10000000000000000"   # huge limits accepted
    assert app.settings.get("ui.animations") == "off"
    out = ui.text()
    assert "whole number" in out and "supersecret" not in out
    import os
    assert os.environ["NVIDIA_API_KEY"] == "nvapi-supersecret-9999"
    assert "supersecret" not in " ".join(str(r) for r in db._all("SELECT * FROM preferences"))
    app, ui = make_app([8, "Max steps", "unlimited", "CANCEL", EXIT, True])
    run_menu(app)
    assert app.settings.get("agent.max_steps") == "0"
    app, ui = make_app([8, "Reset settings", True, "CANCEL", EXIT, True])
    app.settings.set("agent.max_steps", "5")
    run_menu(app)
    assert app.settings.get("agent.max_steps") == "0"


def test_10_help(make_app):
    app, ui = make_app([9, EXIT, True])
    run_menu(app)
    out = ui.text()
    for cmd in SLASH_COMMANDS:
        assert cmd in out, cmd
    assert "Ctrl+C" in out


def test_1_new_session_runs_agent_end_to_end(make_app, db, tmp_path):
    replies = ['["create file", "verify"]',
               "Creating.\n" + tool_block("write_file", path="hi.py", content="print('hi')\n"),
               tool_block("run_command", command="python3 hi.py"),
               tool_block("finish", summary="Created and ran hi.py")]
    app, ui = make_app([0, "Scratch workspace", EXIT, True], replies=replies)
    app.settings.set("agent.auto_approve", "all")
    lines = iter(["make hi.py", "/menu"])
    app._read_input = lambda session: next(lines)
    run_menu(app)
    out = ui.text()
    assert (tmp_path / "projects" / "scratch" / "hi.py").read_text() == "print('hi')\n"
    assert "write_file" in out and "Created and ran hi.py" in out and "Done" in out
    s = db.list_sessions()[0]
    assert s["title"] == "make hi.py" and s["n_messages"] >= 4


def test_1_session_without_key_gives_clear_error(make_app):
    app, ui = make_app([0, "Scratch workspace", EXIT, True], configured=False)
    lines = iter(["do something", "/menu"])
    app._read_input = lambda session: next(lines)
    run_menu(app)
    assert "is not set" in ui.text()


# ----------------------------------------------------------------- slash commands
@pytest.fixture
def chat(make_app, db, tmp_path):
    def _chat(answers=(), replies=()):
        app, ui = make_app(answers, replies)
        root = tmp_path / "cp"
        root.mkdir(exist_ok=True)
        (root / "test_a.py").write_text("def test_a():\n    assert True\n")
        pid = db.get_project("cp")["id"] if db.get_project("cp") else db.create_project("cp", str(root))
        app.project = db.get_project(pid)
        app.session_id = db.create_session(pid, "nvidia", "m")
        return app, ui
    return _chat


def test_slash_help_status_clear_unknown(chat):
    app, ui = chat()
    assert app.handle_command("/help") is None and "Slash commands" in ui.text()
    app.handle_command("/status")
    assert "cp" in ui.text() and "Provider" in ui.text()
    app.handle_command("/clear")
    app.handle_command("/bogus")
    assert "Unknown command" in ui.text()
    app.handle_command("/hel")
    assert "Did you mean /help" in ui.text()


def test_slash_model_provider_direct_and_menu(chat):
    app, ui = chat()
    app.handle_command("/model brand/new-model")
    assert app.providers.current_model() == "brand/new-model"
    app.handle_command("/provider gemini")
    assert app.providers.current_name == "gemini" and app.providers.current_model() == "gemini-2.0-flash"
    app.handle_command("/provider nonsense")
    assert "Unknown provider" in ui.text()
    ui.feed("nvidia")
    app.handle_command("/provider")                            # menu
    assert app.providers.current_name == "nvidia"
    app.ui.filter_select = lambda t, o, threshold=15: "fake-2"
    app.handle_command("/model")                               # menu
    assert app.providers.current_model() == "fake-2"


def test_slash_project_variants(chat, db):
    app, ui = chat()
    app.handle_command("/project list")
    assert "Projects" in ui.text()
    app.handle_command("/project info")
    assert "managed" in ui.text() or "Path" in ui.text()
    ui.feed("")
    assert app.handle_command("/project new fresh-one") == "switch"
    assert app.project["name"] == "fresh-one"
    assert app.handle_command("/project open cp") == "switch" and app.project["name"] == "cp"
    app.handle_command("/project open nope")
    assert "No project named" in ui.text()
    app.handle_command("/project bogus")
    assert "Usage" in ui.text()
    ui.feed("CANCEL")
    app.handle_command("/project")                              # opens project manager
    assert "Manage the current project" in ui.log


def test_slash_search_test_git_tasks_history_settings(chat, db, monkeypatch):
    monkeypatch.setattr(webtool, "search", lambda ctx, q, n=5: ([{"title": "R", "url": "http://r", "snippet": "s"}], "tavily"))
    app, ui = chat()
    app.handle_command("/search python lists")
    assert "via tavily" in ui.text()
    app.handle_command("/test")
    assert "TESTS PASSED" in ui.text()
    app.handle_command("/git")
    assert "git_status" in ui.text()
    app.handle_command("/tasks")
    assert "No plan yet" in ui.text()
    db.replace_tasks(app.session_id, app.project["id"], ["step one"])
    app.handle_command("/tasks")
    assert "step one" in ui.text()
    ui.feed("CANCEL")
    app.handle_command("/history")
    assert "Conversations" in ui.log or "No conversations yet" in ui.text()
    ui.feed("CANCEL")
    app.handle_command("/settings")
    assert "Settings" in ui.log


def test_slash_navigation_results(chat):
    app, ui = chat()
    assert app.handle_command("/menu") == "menu"
    assert app.handle_command("/exit") == "menu"
    assert app.handle_command("/quit") == "quit"
    assert app.handle_command("/new") == "switch"


def test_slash_quit_ends_application(make_app):
    app, ui = make_app([0, "Scratch workspace"])
    lines = iter(["/quit"])
    app._read_input = lambda session: next(lines)
    run_menu(app)
    assert "Goodbye" in ui.text()


def test_every_advertised_slash_command_is_handled(chat, monkeypatch):
    monkeypatch.setattr(webtool, "search", lambda ctx, q, n=5: ([], "tavily"))
    for cmd in SLASH_COMMANDS:
        app, ui = chat([ "CANCEL"] * 6)
        ui.feed(*["CANCEL"] * 6)
        out = app.handle_command(cmd + (" test" if cmd == "/search" else ""))
        assert "Unknown command" not in ui.text(), cmd


def test_strip_tool_blocks():
    assert strip_tool_blocks("Hi\n" + tool_block("x") + "\nbye") == "Hi\n\nbye"
