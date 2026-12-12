"""Drives every menu option and slash command through a scripted UI (no TTY, no network)."""
import io

import pytest
from rich.console import Console

import interface.app as app_mod
from config.settings import Settings
from interface.app import HOME_MENU, PROJECT_MENU, SCRATCH, SLASH_COMMANDS, CodeDroidApp
from interface.theme import RICH_THEME
from interface.blocks import Block
from interface.ui import GoHome, UI, strip_tool_blocks
from providers import ProviderManager
from tests.conftest import ScriptedProvider, tool_block
from tools import web as webtool

EXIT = len(HOME_MENU) - 1
CHAT, PROJECTS, SETTINGS = 0, 1, 2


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
        self.select_kw = kw
        if ans == "CANCEL":
            return cancel_value
        if ans == "HOME":                         # the touch "⌂ Home" button
            raise GoHome()
        if isinstance(ans, int):
            assert 0 <= ans < len(labels), f"{ans} out of range for {title}"
            return ans
        for i, l in enumerate(labels):
            if l.lower().startswith(ans.lower()):
                return i
        raise AssertionError(f"no option {ans!r} in {labels} for {title}")

    def grid_select(self, title, options, default=0, cancel_value=None, **kw):
        return self.select(title, options, default, cancel_value)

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


# ----------------------------------------------------------------- home menu
def test_home_menu_is_a_2x2_grid_with_four_entries_and_exit_works(make_app):
    assert [m[0] for m in HOME_MENU] == ["Chat", "Projects", "Settings", "Exit"]
    assert [m[0] for m in PROJECT_MENU] == ["Sessions", "Files", "Settings", "Back"]
    app, ui = make_app([EXIT, True])
    run_menu(app)
    assert "Goodbye" in ui.text()
    app, ui = make_app([EXIT, False, "CANCEL", True])     # decline exit once, then Esc -> exit prompt -> yes
    run_menu(app)
    assert "Goodbye" in ui.text()


def test_home_screen_draws_banner_status_and_menu(make_app):
    app, ui = make_app([EXIT, True])
    run_menu(app)
    out = ui.text()
    assert "CodeDroid 1.0.0" in out and "[◉]" in out and "no project open" in out


def test_projects_new_project_creates_dir_db_and_git(make_app, db, tmp_path):
    app, ui = make_app([PROJECTS, 0, "My Cool App!", "a demo", "CANCEL", "CANCEL", EXIT, True])
    run_menu(app)
    p = db.get_project("My-Cool-App")
    assert p and p["description"] == "a demo"
    assert (tmp_path / "projects" / "My-Cool-App").is_dir()
    assert (tmp_path / "projects" / "My-Cool-App" / ".git").exists()
    assert app.project["name"] == "My-Cool-App"
    assert "My-Cool-App" in ui.log or "PROJECT · My-Cool-App" in ui.log       # opened its project menu
    app2, ui2 = make_app([PROJECTS, 0, "My Cool App!", "CANCEL", EXIT, True])  # duplicate rejected
    run_menu(app2)
    assert "already exists" in ui2.text()


def test_projects_empty_state_and_open(make_app, db, tmp_path):
    app, ui = make_app([PROJECTS, "CANCEL", EXIT, True])
    run_menu(app)
    assert "No projects yet" in ui.text()
    db.create_project("alpha", str(tmp_path / "alpha"))
    db.create_project("beta", str(tmp_path / "beta"))
    db.create_project(SCRATCH, str(tmp_path / "scratch"))                      # hidden from the list
    seen = {}
    orig = ScriptedUI.select

    def spy(self, title, options, *a, **k):
        if title == "Projects":
            seen["opts"] = [o[0] for o in options]
        return orig(self, title, options, *a, **k)
    ScriptedUI.select = spy
    try:
        app, ui = make_app([PROJECTS, "beta", "Back", "CANCEL", EXIT, True])
        run_menu(app)
    finally:
        ScriptedUI.select = orig
    assert seen["opts"][0].startswith("＋") and SCRATCH not in seen["opts"] and "alpha" in seen["opts"]
    assert app.project["name"] == "beta" and (tmp_path / "beta").is_dir()


def test_project_menu_sessions_new_and_old(make_app, db, tmp_path):
    pid = db.create_project("proj", str(tmp_path / "proj"))
    old = db.create_session(pid, "nvidia", "m", "old work")
    db.add_message(old, "user", "earlier thing")
    # Sessions (0) -> old session -> View transcript -> back -> back; then New session (0) -> chat -> /exit
    app, ui = make_app([PROJECTS, "proj", 0, 1, "View transcript", "CANCEL", 0, "CANCEL", "CANCEL", "CANCEL",
                        EXIT, True])
    lines = iter(["/exit"])
    app._read_input = lambda session: next(lines)
    run_menu(app)
    out = ui.text()
    assert "earlier thing" in out and "Sessions" in ui.log
    assert len(db.list_sessions(pid)) == 2                                     # the new session was created


def test_project_files_browse_view_and_new_file(make_app, db, tmp_path):
    root = tmp_path / "fp"
    (root / "sub").mkdir(parents=True)
    (root / "hello.py").write_text("print('hello from file')\n")
    (root / "sub" / "inner.txt").write_text("deep")
    (root / ".git").mkdir()
    db.create_project("fp", str(root))
    opts_seen = []
    orig = ScriptedUI.select

    def spy(self, title, options, *a, **k):
        if title.startswith("Files"):
            opts_seen.append((title, [o[0] for o in options]))
        return orig(self, title, options, *a, **k)
    ScriptedUI.select = spy
    try:
        # Files (1): view hello.py, enter sub/, go up, leave
        app, ui = make_app([PROJECTS, "fp", 1, "hello.py", "View", "sub/", "CANCEL", "CANCEL", "CANCEL", "CANCEL",
                            EXIT, True])
        run_menu(app)
    finally:
        ScriptedUI.select = orig
    assert "hello from file" in ui.text()
    top = opts_seen[0][1]
    assert top[0].startswith("＋") and "sub/" in top and "hello.py" in top and ".git/" not in top
    assert any(t.startswith("Files /sub/") for t, _ in opts_seen)


def test_safe_join_blocks_escape(make_app, tmp_path):
    app, ui = make_app()
    root = (tmp_path / "r").resolve()
    root.mkdir()
    assert app._safe_join(root, root, "a/b.txt") == root / "a" / "b.txt"
    assert app._safe_join(root, root, "../evil.txt") is None
    assert app._safe_join(root, root, "/etc/passwd") is None


def test_chat_panel_lists_only_scratch_chats_and_starts_new(make_app, db, tmp_path):
    pid = db.create_project("other", str(tmp_path / "other"))
    db.create_session(pid, "nvidia", "m", "project session")
    scratch = db.create_project(SCRATCH, str(tmp_path / "projects" / SCRATCH))
    db.create_session(scratch, "nvidia", "m", "quick chat")
    seen = {}
    orig = ScriptedUI.select

    def spy(self, title, options, *a, **k):
        if title == "Chats":
            seen["opts"] = [o[0] for o in options]
        return orig(self, title, options, *a, **k)
    ScriptedUI.select = spy
    try:
        app, ui = make_app([CHAT, "CANCEL", EXIT, True])
        run_menu(app)
    finally:
        ScriptedUI.select = orig
    assert seen["opts"][0].startswith("＋ New chat") and "quick chat" in seen["opts"]
    assert "project session" not in seen["opts"] and seen["opts"][-1].startswith("⌕")
    assert app.project is None                                                  # chat leaves no project open


def test_chat_new_chat_runs_agent_end_to_end(make_app, db, tmp_path):
    replies = ['["create file", "verify"]',
               "Creating.\n" + tool_block("write_file", path="hi.py", content="print('hi')\n"),
               tool_block("run_command", command="python3 hi.py"),
               tool_block("finish", summary="Created and ran hi.py")]
    app, ui = make_app([CHAT, 0, EXIT, True], replies=replies)
    app.settings.set("agent.auto_approve", "all")
    lines = iter(["make hi.py", "/menu"])
    app._read_input = lambda session: next(lines)
    run_menu(app)
    out = ui.text()
    assert (tmp_path / "projects" / "scratch" / "hi.py").read_text() == "print('hi')\n"
    assert "write_file" in out and "Created and ran hi.py" in out
    s = db.list_sessions()[0]
    assert s["title"] == "make hi.py" and s["n_messages"] >= 4


def test_chat_without_key_gives_clear_error(make_app):
    app, ui = make_app([CHAT, 0, EXIT, True], configured=False)
    lines = iter(["do something", "/menu"])
    app._read_input = lambda session: next(lines)
    run_menu(app)
    assert "is not set" in ui.text()


def test_settings_provider_and_model(make_app):
    app, ui = make_app([SETTINGS, "AI provider", "gemini", "CANCEL", EXIT, True])
    run_menu(app)
    assert app.providers.current_name == "gemini" and app.settings.get("provider") == "gemini"
    app, ui = make_app([SETTINGS, "AI provider", 0, "CANCEL", EXIT, True], configured=False)
    run_menu(app)
    assert "is not set" in ui.text()


def test_settings_model_discovered_manual_and_unconfigured(make_app):
    app, ui = make_app([SETTINGS, "AI model", "CANCEL", EXIT, True])
    seen = {}

    def pick(title, opts, threshold=15):
        seen["opts"] = opts
        return "other/model-3"
    app.ui.filter_select = pick
    run_menu(app)
    assert app.providers.current_model() == "other/model-3"
    assert "fake-model" in seen["opts"] and seen["opts"][-1].startswith("✎")   # discovered list + manual entry
    app, ui = make_app([SETTINGS, "AI model", "acme/custom-1", "CANCEL", EXIT, True])
    app.ui.filter_select = lambda title, opts, threshold=15: opts[-1]          # choose manual entry
    run_menu(app)
    assert app.providers.current_model() == "acme/custom-1"
    app, ui = make_app([SETTINGS, "AI model", "CANCEL", EXIT, True], configured=False)
    app.ui.filter_select = lambda title, opts, threshold=15: None
    run_menu(app)
    assert "showing suggested models" in ui.text()


def test_settings_web_search_read_summarise(make_app, monkeypatch):
    results = [{"title": "Doc [1]", "url": "http://x/doc", "snippet": "snip [brackets]"}]
    monkeypatch.setattr(webtool, "search", lambda ctx, q, n=5: (results, "tavily"))
    monkeypatch.setattr(webtool, "web_fetch", lambda ctx, a: "PAGE BODY")
    app, ui = make_app([SETTINGS, "Web search", "Search the web", "python asyncio", "Summarise", "Read a result", 0,
                        "New search", "", "CANCEL", "CANCEL", EXIT, True], replies=["Summary with [1]."])
    run_menu(app)
    out = ui.text()
    assert "via tavily" in out and "Summary with" in out and "PAGE BODY" in out and "snip [brackets]" in out


def test_settings_web_search_failure_is_reported_and_fallback_editable(make_app, monkeypatch):
    def boom(ctx, q, n=5):
        raise RuntimeError("search offline")
    monkeypatch.setattr(webtool, "search", boom)
    app, ui = make_app([SETTINGS, "Web search", "Search the web", "q", "", "Fallback", "none", "CANCEL", "CANCEL",
                        EXIT, True])
    run_menu(app)
    assert "search offline" in ui.text() and app.settings.get("search.fallback") == "none"


def test_project_settings_every_option(make_app, db, tmp_path):
    root = tmp_path / "pm"
    root.mkdir()
    (root / "main.py").write_text("print(1)")
    (root / "test_main.py").write_text("def test_x():\n    assert True\n")
    db.create_project("pm", str(root), "managed")
    # via the real navigation: Projects -> pm -> Settings (2)
    app, ui = make_app([PROJECTS, "pm", 2, "CANCEL", "CANCEL", "CANCEL", EXIT, True])
    run_menu(app)
    app, ui = make_app([])                                               # nothing to manage without a project
    assert app.project_manager() is None
    assert any("Open a project first" in msg for _, msg in ui._flash)
    app, ui = make_app(["Project info", "Plan & task", "Git status", "Run tests",
                        "Rename", "pm-renamed", "CANCEL"])
    app.project = db.get_project("pm")
    app.project_manager()
    out = ui.text()
    assert "managed" in out and "Python (2)" in out
    assert "No active session" in out and "TESTS PASSED" in out and "git_status" in out
    assert app.project["name"] == "pm-renamed" and db.get_project("pm-renamed")


def test_project_settings_has_no_back_row_and_no_project_switching(make_app, db, tmp_path):
    root = tmp_path / "menu"
    root.mkdir()
    db.create_project("menu", str(root))
    seen = {}
    orig = ScriptedUI.select

    def spy(self, title, options, *a, **k):
        if title == "Manage the current project":
            seen["labels"] = [o[0] for o in options]
        return orig(self, title, options, *a, **k)
    ScriptedUI.select = spy
    try:
        app, ui = make_app(["CANCEL"])
        app.project = db.get_project("menu")
        app.project_manager()
    finally:
        ScriptedUI.select = orig
    labels = [l.lower() for l in seen["labels"]]
    assert "back" not in labels                                         # the bottom Back button is the only one
    assert not any("all projects" in l or "switch project" in l for l in labels)
    assert labels[0] == "project info" and labels[-1] == "delete project files"


def test_removing_a_project_from_its_settings_returns_to_the_project_list(make_app, db, tmp_path):
    root = tmp_path / "bye"
    root.mkdir()
    db.create_project("bye", str(root))
    app, ui = make_app(["Remove from list", True])                     # no further menu input is needed
    app.project = db.get_project("bye")
    assert app.project_manager() is None and app.project is None and db.get_project("bye") is None


def test_project_settings_remove_and_delete_files(make_app, db, tmp_path):
    root = tmp_path / "gone"
    root.mkdir()
    (root / "f.txt").write_text("data")
    db.create_project("gone", str(root))
    app, ui = make_app(["Remove from list", True, "CANCEL"])
    app.project = db.get_project("gone")
    app.project_manager()
    assert db.get_project("gone") is None and root.exists()            # record only
    db.create_project("gone2", str(root))
    app, ui = make_app(["Delete project files", True, "WRONG", "CANCEL"])
    app.project = db.get_project("gone2")
    app.project_manager()
    assert root.exists() and "Nothing deleted" in ui.text()            # name mismatch protects
    app, ui = make_app(["Delete project files", True, "gone2", "CANCEL"])
    app.project = db.get_project("gone2")
    app.project_manager()
    assert not root.exists() and db.get_project("gone2") is None
    assert list((tmp_path / "home" / "backups").glob("deleted-project-gone2-*/f.txt"))


def test_chat_all_conversations_resume_view_delete(make_app, db, tmp_path):
    app, ui = make_app([CHAT, "⌕ All", "CANCEL", EXIT, True])      # nothing saved -> info line
    run_menu(app)
    pid = db.create_project("h", str(tmp_path / "h"))
    sid = db.create_session(pid, "nvidia", "m", "old chat")
    db.add_message(sid, "user", "build a thing")
    db.add_message(sid, "assistant", "sure\n" + tool_block("list_dir"))
    db.log_run(sid, 1, "tool", "list_dir", {}, "files", True)
    app, ui = make_app([CHAT, "⌕ All", 0, "View transcript", "View agent actions", "Back",
                        "CANCEL", "CANCEL", EXIT, True])
    run_menu(app)
    out = ui.text()
    assert "build a thing" in out and "tool call(s)" in out and "list_dir" in out
    app, ui = make_app([CHAT, "⌕ All", 0, "Delete", True, "CANCEL", EXIT, True])
    run_menu(app)
    assert db.list_sessions() == []
    # resume: enters chat with transcript shown; "/menu" jumps straight back to the home grid
    sid = db.create_session(pid, "nvidia", "m", "resumable")
    db.add_message(sid, "user", "earlier request")
    app, ui = make_app([CHAT, "⌕ All", 0, "Resume", EXIT, True])
    lines = iter(["/menu"])
    app._read_input = lambda session: next(lines)
    run_menu(app)
    assert "Resumed" in ui.text() and "earlier request" in ui.text()
    assert app.project is None or app.project["name"] == "h"


def test_settings_every_kind_and_api_keys(make_app, db):
    app, ui = make_app([
        SETTINGS, "Auto-approve", "edits", "Max steps", "40", "Max steps", "unlimited", "Max steps", "abc",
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
    app, ui = make_app([SETTINGS, "Max steps", "unlimited", "CANCEL", EXIT, True])
    run_menu(app)
    assert app.settings.get("agent.max_steps") == "0"
    app, ui = make_app([SETTINGS, "Reset settings", True, "CANCEL", EXIT, True])
    app.settings.set("agent.max_steps", "5")
    run_menu(app)
    assert app.settings.get("agent.max_steps") == "0"


def test_settings_help(make_app):
    app, ui = make_app([SETTINGS, "Help", "CANCEL", EXIT, True])
    run_menu(app)
    out = ui.text()
    for cmd in SLASH_COMMANDS:
        assert cmd in out, cmd
    assert "Ctrl+C" in out and "Chat · Projects · Settings · Exit" in out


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
    assert app.handle_command("/menu") == "home"
    assert app.handle_command("/exit") == "menu"
    assert app.handle_command("/quit") == "quit"
    assert app.handle_command("/new") == "switch"


def test_slash_quit_ends_application(make_app):
    app, ui = make_app([CHAT, 0])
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


# ----------------------------------------------------------------- navigation: Back / Home / touch
def test_home_button_unwinds_every_menu_to_the_home_grid(make_app, db, tmp_path):
    db.create_project("proj", str(tmp_path / "proj"))
    app, ui = make_app([PROJECTS, "proj", 0, "HOME", CHAT, "HOME", SETTINGS, "HOME", EXIT, True])
    run_menu(app)
    assert "Goodbye" in ui.text() and ui.can_home is False


def test_back_unwinds_exactly_one_level(make_app, db, tmp_path):
    db.create_project("proj", str(tmp_path / "proj"))
    # Sessions -> Back (to project menu) -> Files -> Back -> project Back -> projects Back -> home
    app, ui = make_app([PROJECTS, "proj", 0, "CANCEL", 1, "CANCEL", "CANCEL", "CANCEL", EXIT, True])
    run_menu(app)
    assert ui.log[:6] == ["MENU", "Projects", "PROJECT · proj", "Sessions", "PROJECT · proj", "Files /"]
    assert ui.log[6:9] == ["PROJECT · proj", "Projects", "MENU"] and "Goodbye" in ui.text()


def test_files_shows_up_label_inside_a_subfolder(make_app, db, tmp_path):
    root = tmp_path / "fp"
    (root / "sub").mkdir(parents=True)
    db.create_project("fp", str(root))
    labels = []
    orig = ScriptedUI.select

    def spy(self, title, options, *a, **k):
        if title.startswith("Files"):
            labels.append((title, k.get("back")))
        return orig(self, title, options, *a, **k)
    ScriptedUI.select = spy
    try:
        app, ui = make_app([PROJECTS, "fp", 1, "sub/", "CANCEL", "CANCEL", "CANCEL", "CANCEL", EXIT, True])
        run_menu(app)
    finally:
        ScriptedUI.select = orig
    assert labels[0][1] == "← Back" and labels[1] == ("Files /sub/", "← Up")


def test_touch_setting_switches_buttons_off_and_on(make_app):
    app, ui = make_app([SETTINGS, "Touch buttons", "off", "CANCEL", EXIT, True])
    run_menu(app)
    assert app.settings.get("ui.touch") == "off" and ui.mouse is False
    app, ui = make_app([SETTINGS, "Touch buttons", "on", "CANCEL", EXIT, True])
    run_menu(app)
    assert ui.mouse is True


def test_chat_toolbar_has_back_home_help_buttons_only_with_touch_on(make_app):
    app, ui = make_app()
    text = "".join(f[1] for f in app._toolbar())
    assert "← Back" in text and "⌂ Home" in text and "? Help" in text
    assert sum(1 for f in app._toolbar() if len(f) == 3) == 3          # each button has a tap handler
    ui.mouse = False
    assert "← Back" not in "".join(f[1] for f in app._toolbar())


# ----------------------------------------------------------------- collapsible details blocks
def test_command_output_becomes_a_collapsible_block_not_a_wall_of_text(make_app, db, tmp_path):
    replies = ['["run it", "check"]', tool_block("run_command", command="printf 'a\\nb\\nc\\n'"),
               tool_block("finish", summary="ran it")]
    app, ui = make_app([CHAT, 0, EXIT, True], replies=replies)
    app.settings.set("agent.auto_approve", "all")
    lines = iter(["create a script that prints three lines and run it", "/menu"])
    app._read_input = lambda session: next(lines)
    run_menu(app)
    out = ui.text()
    assert "run_command" in out and "│ a" in out and "[exit code 0]" in out   # no prompt -> printed expanded
    assert "Worked" in out and "ran it" in out


def test_blocks_wait_above_the_prompt_and_tapping_toggles_them(make_app):
    from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
    from prompt_toolkit.data_structures import Point
    app, ui = make_app()
    assert "".join(f[1] for f in app._prompt_message()).endswith("❯ ")
    ui.pending_blocks = [Block("Thinking", ["a", "b"], "2 lines"), Block("run_command", ["x"], "1 line", "ok")]
    frags = app._blocks_fragments()
    text = "".join(f[1] for f in frags)
    assert "▶ Thinking" in text and "▶ ✓ run_command" in text
    handlers = [f[2] for f in frags if len(f) == 3]
    assert handlers and not ui.pending_blocks[0].open
    ev = MouseEvent(Point(0, 0), MouseEventType.MOUSE_UP, MouseButton.LEFT, frozenset())
    handlers[0](ev)                                    # the first handler belongs to block 0's header
    assert ui.pending_blocks[0].open and not ui.pending_blocks[1].open
    assert "▼ Thinking" in "".join(f[1] for f in app._blocks_fragments())


def test_expand_prints_the_last_runs_details_in_full(make_app):
    app, ui = make_app()
    app.handle_command("/expand")
    assert "No details" in ui.text()
    ui.last_blocks = [Block("Thinking", ["deep thought " + "x" * 10], "1 line")]
    app.handle_command("/expand")
    assert "▼ Thinking" in ui.text() and "deep thought" in ui.text()


def test_help_is_split_into_collapsible_sections(make_app):
    blocks = CodeDroidApp._help_blocks()
    titles = [b.title for b in blocks]
    assert "Moving around" in titles and len(blocks) >= 4
    assert blocks[0].open and not any(b.open for b in blocks[1:])
    assert all(b.body and b.meta.endswith("lines") for b in blocks)


# ----------------------------------------------------------------- effort (// selector)
def _completions(text):
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document
    comp = app_mod._make_chat_completer()
    return list(comp.get_completions(Document(text, len(text)), CompleteEvent()))


def test_double_slash_lists_the_effort_levels_and_single_slash_lists_commands():
    got = _completions("//")
    assert [c.text for c in got] == ["//low", "//medium", "//high", "//max"]
    assert all(c.display_meta_text for c in got) and all(c.start_position == -2 for c in got)
    assert [c.text for c in _completions("//hi")] == ["//high"]
    assert _completions("//zzz") == []
    slash = _completions("/")
    assert {c.text for c in slash} == set(SLASH_COMMANDS) and "/effort" in {c.text for c in slash}
    assert [c.text for c in _completions("/mo")] == ["/model"]
    assert _completions("hello") == [] and _completions("/model\nmore") == []


def test_effort_default_comes_from_settings_and_session_override_wins(chat):
    app, ui = chat()
    app._chat_depth = 1                                        # notices print inline inside a chat
    assert app.runner.current_effort() == "medium"
    app.settings.set("agent.effort", "high")
    assert app.runner.current_effort() == "high" and app.runner.build_config().effort == "high"
    app.cmd_effort("low")
    assert app.runner.current_effort() == "low" and "Effort set to low" in ui.text()
    assert app.settings.get("agent.effort") == "high"          # `//` changes this chat only
    app.cmd_effort("default")
    assert app.runner.current_effort() == "high"
    app.cmd_effort("ma")                                       # unique prefix ("m" alone is ambiguous)
    assert app.runner.current_effort() == "max"
    app.cmd_effort("bogus")
    assert "Unknown effort" in ui.text() and app.runner.current_effort() == "max"


def test_bare_double_slash_opens_the_selector(chat):
    app, ui = chat(answers=[2])                                # index 2 = high
    app.cmd_effort("")
    assert ui.log == ["Effort for this chat"] and app.runner.effort == "high"
    app, ui = chat(answers=["CANCEL"])
    app.cmd_effort("")
    assert app.runner.effort is None


def test_double_slash_in_the_chat_loop_sets_effort_and_is_not_sent_to_the_agent(make_app, tmp_path):
    app, ui = make_app([CHAT, 0, EXIT, True], replies=[])
    lines = iter(["//high", "/menu"])
    app._read_input = lambda session: next(lines)
    run_menu(app)
    assert "Effort set to high" in ui.text()
    assert not app.test_provs[0].requests if hasattr(app.test_provs[0], "requests") else True


def test_effort_levels_change_the_prompt_and_low_skips_planning(chat):
    from core.orchestrator import EFFORT_PROMPTS
    app, _ = chat()
    app.settings.set("agent.planning", "on")
    assert app.runner.build_config().planning is True
    app.cmd_effort("low")
    assert app.runner.build_config().planning is False          # no separate planning round trip
    assert EFFORT_PROMPTS["medium"] == ""                       # default prompt is unchanged
    assert all(EFFORT_PROMPTS[k] for k in ("low", "high", "max"))


def test_effort_setting_is_in_settings_and_new_chats_reset_it(chat):
    app, ui = chat()
    assert any(r[0] == "agent.effort" and r[3] == ["low", "medium", "high", "max"] for r in app_mod.SETTING_ROWS)
    app.runner.effort = "max"
    app.session_id = None
    lines = iter(["/menu"])
    app._read_input = lambda session: next(lines)
    app.chat_loop(app.db.create_session(app.project["id"], "nvidia", "m"))
    assert app.runner.effort is None                            # every chat starts at the default


def test_toolbar_shows_the_effort(make_app):
    app, ui = make_app()
    app.cmd_effort("high")
    assert "high" in "".join(f[1] for f in app._toolbar())
