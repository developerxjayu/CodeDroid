"""CodeDroid interactive application: main menu, sub-menus, slash commands, chat loop."""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

from rich.markdown import Markdown
from rich.text import Text

from config import reset as reset_mod
from config import settings as cfg
from config.settings import DATA_DIR, KEY_NAMES, PROJECTS_DIR, TAGLINE, VERSION, Settings, get_key, mask
from database.db import Database
from providers.base import ProviderError
from providers.manager import ProviderManager
from tools import web as webtool
from tools.base import ToolContext
from tools.processes import is_alive, running_count, stop_all
from tools.project import inspect_project

from .animations import boot_sequence, thinking
from .runner import AgentRunner
from .theme import BLUE, CYAN, DIM, GREEN, MAGENTA, PT_STYLE, RED, YELLOW
from .ui import UI

MAIN_MENU = [
    ("New Coding Session", "start the agent"),
    ("Create Project", "new workspace"),
    ("Open Project", "switch / resume"),
    ("Select AI Provider", "NVIDIA NIM · Gemini"),
    ("Select AI Model", "discover or type an ID"),
    ("Web Research", "search the web"),
    ("Project Manager", "files · git · tests · processes"),
    ("Conversation History", "resume sessions"),
    ("Settings", "agent · UI · API keys · reset"),
    ("Help", "commands & shortcuts"),
    ("Exit", ""),
]
MAIN_ICONS = ["▶", "＋", "▤", "◈", "◉", "⌕", "☰", "↺", "⚙", "?", "⏻"]

SLASH_COMMANDS = {
    "/help": "show help", "/model": "switch model  (/model <id>)", "/provider": "switch provider  (/provider <name>)",
    "/project": "project menu  (/project list|new <name>|open <name>|info)", "/search": "web search  (/search <query>)",
    "/test": "run project tests", "/history": "conversation history", "/settings": "settings menu",
    "/ps": "list background processes", "/start": "start a background process  (/start <name> [command])",
    "/stop": "stop a background process  (/stop <name>|all)", "/logs": "show process output  (/logs <name>)",
    "/tasks": "show plan & progress", "/status": "show provider/model/project", "/git": "git status",
    "/new": "start a fresh session", "/clear": "clear the screen", "/menu": "back to main menu",
    "/quit": "exit CodeDroid",
}

HELP_MD = """\
## Moving around
**↑/↓** (or `j`/`k`) move, **Enter** selects, **number keys** jump, **Esc / q** goes back.
Each screen has its own colour and frame; the title bar shows where you are (e.g. *Main ▸ Settings*).

## In a coding session
Type a request in plain English, e.g. *"create a flask todo app with tests"*. CodeDroid plans, writes files,
runs commands, fixes errors and reports back. Greetings and simple questions get a direct answer.
- **Enter** sends. **Pasted text stays together** (many lines = one message).
- **Alt+Enter** or **Ctrl+J** inserts a new line by hand. **Ctrl+C** cancels a running task.
- File edits show a diff and a backup is made first. Destructive commands always ask.
- Servers and bots run in the background: say *"start the telegram bot"* / *"stop the telegram bot"*.

## Slash commands
""" + "\n".join(f"- `{k}` — {v}" for k, v in SLASH_COMMANDS.items()) + """

## Shortcuts (chat prompt)
`F1` help · `F2` model · `F3` provider · `F4` project · `F5` history · `F10` main menu · `Ctrl+L` clear · `Ctrl+D` leave chat

## API keys
Set `NVIDIA_API_KEY`, `GEMINI_API_KEY`, `TAVILY_API_KEY` in your environment or `.env`, or use
Settings → API keys (saved to `~/.codedroid/.env`, kept across restarts). Keys are never shown or put in the database.

## Hard reset
Settings → *Hard reset* permanently erases all CodeDroid data, saved keys, backups and every project.
"""

# key, label, kind, (min, max)
SETTING_ROWS = [
    ("agent.max_steps", "Max steps per task", "int", (0, 10 ** 30)),
    ("agent.max_tokens", "Max reply tokens", "int", (256, 10 ** 8)),
    ("agent.max_retries", "Retries after failures", "int", (0, 10 ** 6)),
    ("agent.planning", "Plan tasks first", "choice", ["on", "off"]),
    ("agent.command_timeout", "Command timeout (sec)", "int", (5, 86400)),
    ("agent.auto_approve", "Auto-approve", "choice", ["off", "edits", "all"]),
    ("ui.show_reasoning", "Show reasoning", "choice", ["on", "off"]),
    ("ui.stream", "Live streaming", "choice", ["on", "off"]),
    ("ui.animations", "Animations", "choice", ["on", "off"]),
    ("search.fallback", "Search fallback", "choice", ["duckduckgo", "none"]),
]
PASTE_GAP = 0.04   # seconds; an Enter this soon after typing is part of a paste, not a submit


def slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")
    return s[:60]


def fmt_time(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "-"


def short_path(p: str, limit: int = 44) -> str:
    home = str(Path.home())
    p = ("~" + p[len(home):]) if p.startswith(home) else p
    return p if len(p) <= limit else "…" + p[-(limit - 1):]


class CodeDroidApp:
    def __init__(self, db: Database, ui: UI | None = None, providers: ProviderManager | None = None,
                 runner: AgentRunner | None = None, boot_animation: bool = True):
        self.db = db
        self.settings = Settings(db)
        self.ui = ui or UI()
        self.providers = providers or ProviderManager(self.settings)
        self.runner = runner or AgentRunner(self.ui, db, self.settings, self.providers)
        self.project: dict | None = None
        self.session_id: int | None = None
        self.boot_animation = boot_animation
        self._pending_resume: int | None = None
        self._chat_depth = 0

    # ================================================================ small helpers
    def _in_chat(self) -> bool:
        return self._chat_depth > 0

    def _notice(self, msg: str, kind: str = "ok"):
        """Confirmation: printed inline inside chat, shown under the next screen header elsewhere."""
        if self._in_chat():
            {"ok": self.ui.ok, "warn": self.ui.warn, "error": self.ui.error}.get(kind, self.ui.info)(msg)
        else:
            self.ui.flash(msg, kind)

    def _rewire_db(self, db: Database):
        self.db = db
        self.settings.db = db
        self.runner.db = db
        self.providers.refresh()

    def _status_lines(self) -> list[Text]:
        prov = self.providers.current
        model = self.providers.current_model()
        width = max(self.ui.console.size.width - 14, 16)
        model = model if len(model) <= width else "…" + model[-(width - 1):]
        l1 = Text.assemble(("AI       ", DIM), (prov.label, f"bold {CYAN}"), ("  ·  ", DIM), (model, CYAN))
        if self.project:
            l2 = Text.assemble(("Project  ", DIM), (self.project["name"], f"bold {MAGENTA}"),
                               ("  " + short_path(self.project["path"], width - len(self.project["name"])), DIM))
        else:
            l2 = Text.assemble(("Project  ", DIM), ("none — create or open one", YELLOW))
        keys = Text("Keys     ", style=DIM)
        for k in KEY_NAMES:
            ok = bool(get_key(k))
            keys.append(f"{k.split('_')[0].lower()} {'●' if ok else '○'}  ", style=GREEN if ok else YELLOW)
        n = running_count(self.db)
        if n:
            keys.append(f"⚙ {n} running", style=f"bold {GREEN}")
        return [l1, l2, keys]

    # ================================================================ boot
    def boot(self):
        steps = [("Loading configuration", lambda: cfg.load_env()),
                 ("Initialising database", lambda: self.db.init()),
                 ("Mounting providers", lambda: self.providers.refresh()),
                 ("Checking toolchain", lambda: shutil.which("git"))]
        boot_sequence(self.ui.console, steps, VERSION, TAGLINE,
                      animate=self.boot_animation and self.settings.is_on("ui.animations"))
        self.ui.dirty = False
        if not any(get_key(k) for k in ("NVIDIA_API_KEY", "GEMINI_API_KEY")):
            self.ui.flash("No AI key found yet. Open Settings → API keys to add one.", "warn")

    # ================================================================ main loop
    def run(self):
        self.boot()
        actions = [self.new_session, self.create_project, self.open_project, self.select_provider,
                   self.select_model, self.web_research, self.project_manager, self.history_menu,
                   self.settings_menu, self.show_help]
        last = 0
        while True:
            if self.ui.eof:
                return
            accent = self.ui.begin_screen("main", ["CodeDroid", "Main menu"], self._status_lines(),
                                          tagline=f"v{VERSION} · {TAGLINE}")
            idx = self.ui.select("What would you like to do?", MAIN_MENU, default=last, accent=accent,
                                 cancel_value=len(MAIN_MENU) - 1, icons=MAIN_ICONS)
            if self.ui.eof:
                return
            if idx is None or idx == len(MAIN_MENU) - 1:
                if self.ui.confirm("Exit CodeDroid?", default=True):
                    self._goodbye()
                    return
                continue
            last = idx
            try:
                result = actions[idx]()
            except KeyboardInterrupt:
                self.ui.warn("Interrupted.")
                result = None
            except Exception as e:  # menu actions must never crash the app
                self.ui.error(f"{e.__class__.__name__}: {e}")
                result = None
            if result == "quit":
                self._goodbye()
                return

    def _goodbye(self):
        n = running_count(self.db)
        if n:
            self.ui.print(Text(f"{n} background process(es) keep running. Manage them in Project Manager → Processes.",
                               style=DIM))
        self.ui.print(Text("Goodbye. Build. Execute. Evolve.", style=f"bold {MAGENTA}"))

    # ================================================================ projects
    def _projects_root(self) -> Path:
        PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
        return PROJECTS_DIR

    def create_project(self, name: str | None = None, description: str | None = None) -> dict | None:
        if name is None:
            self.ui.begin_screen("project", ["Main menu", "Create project"], self._status_lines())
            name = self.ui.ask("Project name")
        if not name:
            return None
        slug = slugify(name)
        if not slug:
            self.ui.error("Project name must contain letters or digits.")
            return None
        if self.db.get_project(slug):
            self.ui.error(f"A project named '{slug}' already exists. Use Open Project.")
            return None
        if description is None:
            description = self.ui.ask("Short description (optional)", default="") or ""
        path = self._projects_root() / slug
        if path.exists() and any(path.iterdir()):
            self.ui.warn(f"{path} already exists and is not empty; it will be adopted as a project.")
        path.mkdir(parents=True, exist_ok=True)
        pid = self.db.create_project(slug, str(path), description)
        self.project = self.db.get_project(pid)
        if shutil.which("git") and not (path / ".git").exists():
            from tools.terminal import run_process
            run_process("git init -q", path, 30)
        self._notice(f"Project '{slug}' created at {short_path(str(path))}")
        return self.project

    def open_project(self, name: str | None = None, offer_chat: bool = True) -> dict | None:
        projects = self.db.list_projects()
        if name:
            p = self.db.get_project(name)
            if not p:
                self.ui.error(f"No project named '{name}'.")
                return None
        else:
            if not projects:
                self.ui.warn("No projects yet.")
                if self.ui.confirm("Create one now?", default=True):
                    return self.create_project()
                return None
            self.ui.begin_screen("project", ["Main menu", "Open project"], self._status_lines())
            opts = [(p["name"], f"{fmt_time(p['last_opened'])} · {short_path(p['path'], 30)}") for p in projects]
            idx = self.ui.select("Which project?", opts, accent=MAGENTA)
            if idx is None:
                return None
            p = projects[idx]
        if not Path(p["path"]).is_dir():
            self.ui.warn(f"Directory {p['path']} is missing; recreating it.")
            Path(p["path"]).mkdir(parents=True, exist_ok=True)
        self.project = p
        self.db.touch_project(p["id"])
        self._notice(f"Opened project '{p['name']}'")
        latest = self.db.latest_session(p["id"])
        if latest and name is None and offer_chat:
            idx = self.ui.select(f"Last session: “{latest['title'] or 'untitled'}” ({fmt_time(latest['updated_at'])})",
                                 ["Resume last session", "Start a new session", "Just open the project"],
                                 cancel_value=2, accent=MAGENTA)
            if idx == 0:
                return self._start_chat(latest["id"]) or p
            if idx == 1:
                return self._start_chat(self._new_session_id()) or p
        return p

    def _ensure_project(self) -> dict | None:
        if self.project:
            return self.project
        projects = self.db.list_projects()
        opts = [(p["name"], short_path(p["path"], 34)) for p in projects] + \
               [("＋ Create new project", ""), ("Scratch workspace", "quick experiments")]
        self.ui.begin_screen("project", ["Main menu", "New session"], self._status_lines())
        idx = self.ui.select("Which project is this session for?", opts, accent=MAGENTA)
        if idx is None:
            return None
        if idx < len(projects):
            self.project = projects[idx]
            self.db.touch_project(self.project["id"])
        elif idx == len(projects):
            return self.create_project()
        else:
            self.project = self.db.get_project("scratch") or self._make_scratch()
        return self.project

    def _make_scratch(self) -> dict:
        path = self._projects_root() / "scratch"
        path.mkdir(parents=True, exist_ok=True)
        pid = self.db.create_project("scratch", str(path), "Scratch workspace")
        return self.db.get_project(pid)

    # ================================================================ sessions
    def _new_session_id(self) -> int:
        return self.db.create_session(self.project["id"] if self.project else None,
                                      self.providers.current_name, self.providers.current_model())

    def new_session(self):
        if not self._ensure_project():
            return None
        return self._start_chat(self._new_session_id())

    def _start_chat(self, session_id: int):
        self.session_id = session_id
        while True:
            result = self.chat_loop(self.session_id)
            if result == "switch":
                if self._pending_resume is not None:
                    self.session_id = self._pending_resume
                    self._pending_resume = None
                else:
                    self.session_id = self._new_session_id()
                continue
            self.ui.dirty = False
            return result

    # ================================================================ chat
    def _prompt_message(self):
        name = self.project["name"] if self.project else "no-project"
        return [("class:hint", f"{name} "), ("class:prompt", "❯ ")]

    def _toolbar(self):
        try:
            from prompt_toolkit.application import get_app
            width = get_app().output.get_size().columns
        except Exception:
            width = 80
        model = self.providers.current_model()
        if width >= 90:
            left = f" {self.providers.current.label} · {model} "
            keys = " Enter send · Alt+Enter newline · F1 help · F10 menu "
        elif width >= 56:
            left = f" {model.split('/')[-1][:26]} "
            keys = " Enter send · F1 help · F10 menu "
        else:
            left = f" {model.split('/')[-1][:18]} "
            keys = " F1 help "
        n = running_count(self.db)
        if n:
            keys += f"· ⚙{n} "
        return [("class:toolbar", left), ("class:toolbar.sep", "│"), ("class:toolbar", keys)]

    def _read_input(self, session) -> str | None:
        if session is None:
            try:
                return input("codedroid ❯ ")
            except EOFError:
                self.ui.eof = True
                return None
            except KeyboardInterrupt:
                return None
        try:
            return session.prompt(self._prompt_message(), bottom_toolbar=self._toolbar)
        except KeyboardInterrupt:
            return ""
        except EOFError:
            return None

    def _make_prompt_session(self):
        if not self.ui.interactive:
            return None
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.styles import Style

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        kb = KeyBindings()
        for key, cmd in (("f1", "/help"), ("f2", "/model"), ("f3", "/provider"), ("f4", "/project"),
                         ("f5", "/history"), ("f10", "/menu")):
            @kb.add(key)
            def _(e, cmd=cmd):
                e.app.exit(result=cmd)

        @kb.add("c-l")
        def _(e):
            e.app.exit(result="/clear")

        # ---- paste handling -------------------------------------------------
        # A terminal without bracketed paste delivers each pasted line break as an Enter key press.
        # Treat an Enter that arrives while more input is already queued, or right after typing,
        # as part of a paste (new line in the same message). A deliberate Enter submits.
        last_insert = {"t": 0.0}

        @kb.add("enter")
        def _(event):
            buf = event.current_buffer
            queued = bool(event.app.key_processor.input_queue)
            if queued or (time.monotonic() - last_insert["t"]) < PASTE_GAP:
                buf.insert_text("\n")
            else:
                buf.validate_and_handle()

        @kb.add("escape", "enter")
        @kb.add("c-j")
        def _(event):
            event.current_buffer.insert_text("\n")

        session = PromptSession(
            history=FileHistory(str(DATA_DIR / "prompt_history")),
            completer=WordCompleter(list(SLASH_COMMANDS), ignore_case=True, sentence=True),
            complete_while_typing=True, key_bindings=kb, style=Style.from_dict(PT_STYLE), multiline=True,
            prompt_continuation=lambda width, line_number, is_soft_wrap: [("class:hint", "┆ ".rjust(width))])

        def on_insert(_buf):
            last_insert["t"] = time.monotonic()
        session.default_buffer.on_text_insert += on_insert
        return session

    def chat_loop(self, session_id: int) -> str:
        self._chat_depth += 1
        try:
            return self._chat_loop(session_id)
        finally:
            self._chat_depth -= 1

    def _chat_loop(self, session_id: int) -> str:
        self.session_id = session_id
        lines = self._status_lines()[:2]
        lines.append(Text("Enter sends · pasted text stays together · / for commands · Ctrl+D leaves", style=DIM))
        self.ui.begin_screen("chat", [f"Session #{session_id}", self.project["name"] if self.project else "no project"],
                             lines)
        history = self.db.get_messages(session_id)
        if history:
            self.ui.info(f"Resumed — {len(history)} earlier messages. Last ones:")
            self._show_transcript(history[-4:])
        session = self._make_prompt_session()
        while True:
            text = self._read_input(session)
            if text is None:
                return "menu"
            text = text.strip()
            if not text:
                continue
            if text.startswith("/") and "\n" not in text:
                action = self.handle_command(text)
                if action in ("menu", "quit", "switch"):
                    return action
                continue
            if not self.project:
                self.ui.error("No project is open. Use /project to open or create one.")
                continue
            self.runner.run(text, self.project, session_id)

    # ================================================================ slash commands
    def handle_command(self, line: str) -> str | None:
        parts = line.strip().split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        handlers = {
            "/help": self.show_help, "/?": self.show_help,
            "/model": lambda: self.cmd_model(arg), "/provider": lambda: self.cmd_provider(arg),
            "/project": lambda: self.cmd_project(arg), "/search": lambda: self.cmd_search(arg),
            "/test": self.cmd_test, "/history": self.history_menu, "/settings": self.settings_menu,
            "/ps": self.cmd_ps, "/start": lambda: self.cmd_start(arg), "/stop": lambda: self.cmd_stop(arg),
            "/logs": lambda: self.cmd_logs(arg),
            "/tasks": self.show_tasks, "/status": self.show_status, "/git": self.cmd_git,
            "/new": self.cmd_new, "/clear": lambda: self.ui.console.clear(),
            "/menu": lambda: "menu", "/exit": lambda: "menu", "/quit": lambda: "quit",
        }
        fn = handlers.get(cmd)
        if not fn:
            close = [c for c in SLASH_COMMANDS if c.startswith(cmd[:3])]
            self.ui.warn(f"Unknown command {cmd}." + (f" Did you mean {', '.join(close)}?" if close else " Try /help."))
            return None
        try:
            return fn()
        except KeyboardInterrupt:
            self.ui.warn("Interrupted.")
        except Exception as e:
            self.ui.error(f"{cmd} failed: {e.__class__.__name__}: {e}")
        return None

    def show_help(self):
        self.ui.begin_screen("main", ["CodeDroid", "Help"]) if not self._in_chat() else None
        self.ui.panel(Markdown(HELP_MD), "CodeDroid Help", border=CYAN)
        if not self._in_chat():
            self.ui.pause()
            self.ui.dirty = False

    def show_status(self):
        p = self.project
        rows = [["Provider", self.providers.current.label], ["Model", self.providers.current_model()],
                ["Project", f"{p['name']} ({p['path']})" if p else "none"],
                ["Session", str(self.session_id or "-")],
                ["Auto-approve", "edits (this session)" if self.runner.session_auto_edits else self.settings.get("agent.auto_approve")],
                ["Background", f"{running_count(self.db)} running"]]
        self.ui.table("Status", ["Item", "Value"], rows)

    def show_tasks(self):
        if not self.session_id:
            self.ui.warn("No active session.")
            return
        tasks = self.db.list_tasks(self.session_id)
        if not tasks:
            self.ui.info("No plan yet. Give the agent a task first.")
            return
        mark = {"done": "✔", "pending": "○", "in_progress": "◐"}
        self.ui.table("Plan & progress", ["#", "Status", "Task"],
                      [[i, mark.get(t["status"], "○") + " " + t["status"], t["title"]] for i, t in enumerate(tasks, 1)])

    def cmd_new(self):
        if not self.project:
            self.ui.error("Open a project first (/project).")
            return None
        self._pending_resume = None
        return "switch"

    def cmd_model(self, arg: str):
        if arg:
            self.providers.set_model(arg)
            self._notice(f"Model set to {arg} ({self.providers.current.label}).")
        else:
            self.select_model()

    def cmd_provider(self, arg: str):
        if arg:
            self.providers.set_provider(arg)
            self._notice(f"Provider set to {self.providers.current.label}; model {self.providers.current_model()}.")
            self._warn_missing_key()
        else:
            self.select_provider()

    def cmd_project(self, arg: str):
        sub, _, rest = arg.partition(" ")
        sub, rest = sub.lower(), rest.strip()
        if sub == "list":
            self._list_projects()
        elif sub == "new":
            ui_desc = ""
            if self.create_project(rest or None, ui_desc if rest else None):
                return "switch"
        elif sub == "open":
            if not rest:
                self.ui.warn("Usage: /project open <name>")
                return None
            if self._open_for_chat(rest):
                return "switch"
        elif sub == "info":
            self.project_info()
        elif sub == "":
            return self.project_manager() or None
        else:
            self.ui.warn("Usage: /project [list | new <name> | open <name> | info]")
        return None

    def _open_for_chat(self, name: str) -> bool:
        p = self.db.get_project(name)
        if not p:
            self.ui.error(f"No project named '{name}'.")
            return False
        self.project = p
        self.db.touch_project(p["id"])
        self.ui.ok(f"Switched to '{p['name']}'")
        return True

    def _list_projects(self):
        ps = self.db.list_projects()
        if not ps:
            self.ui.info("No projects yet.")
            return
        self.ui.table("Projects", ["Name", "Path", "Last opened"],
                      [[("▸ " if self.project and p["id"] == self.project["id"] else "  ") + p["name"], p["path"],
                        fmt_time(p["last_opened"])] for p in ps])

    def cmd_search(self, query: str):
        if not query:
            query = self.ui.ask("Search query") or ""
        if query:
            self._do_search(query)

    def _run_tool(self, name: str, args: dict, title: str | None = None):
        """Run one tool for the current project and show its result like an agent tool result."""
        if not self.project:
            self.ui.error("Open a project first.")
            return None
        res = self.runner.registry.execute(self.runner.make_ctx(self.project), name, args)
        self.ui.dirty = True
        self.runner._render_result({"name": title or name, "ok": res.ok, "output": res.output.replace("\r", "")}
                                   if not res.ok or name not in {"stop_process"} else
                                   {"name": title or name, "ok": res.ok, "output": res.output})
        return res

    def cmd_test(self):
        if self.project:
            self.ui.info("Running project tests…")
        self._run_tool("run_tests", {})

    def cmd_git(self):
        self._run_tool("git_status", {})

    # ---- background processes
    def cmd_ps(self):
        self._run_tool("list_processes", {}, "background processes")

    def cmd_start(self, arg: str):
        name, _, command = arg.partition(" ")
        if not name:
            self.ui.warn("Usage: /start <name> [command]   e.g. /start telegram-bot python bot.py")
            return
        self._run_tool("start_process", {"name": name, "command": command.strip()})

    def cmd_stop(self, arg: str):
        if not arg:
            name = self._pick_process("Which process should stop?", running_only=True)
            if not name:
                return
            arg = name
        self._run_tool("stop_process", {"name": arg.strip()})

    def cmd_logs(self, arg: str):
        name, _, n = arg.partition(" ")
        if not name:
            name = self._pick_process("Show logs of which process?") or ""
        if name:
            self._run_tool("process_logs", {"name": name, "lines": int(n) if n.strip().isdigit() else 40})

    def _pick_process(self, title: str, running_only: bool = False) -> str | None:
        if not self.project:
            self.ui.error("Open a project first.")
            return None
        rows = self.db.list_processes(self.project["id"])
        if running_only:
            rows = [r for r in rows if is_alive(r["pid"], r["ident"])]
        if not rows:
            self.ui.info("No background processes." if not running_only else "Nothing is running.")
            return None
        opts = [(r["name"], ("running · " if is_alive(r["pid"], r["ident"]) else "stopped · ") + r["command"][:34])
                for r in rows]
        idx = self.ui.select(title, opts, accent="#ff9f43")
        return None if idx is None else rows[idx]["name"]

    def processes_menu(self):
        while True:
            lines = self._project_card()
            accent = self.ui.begin_screen("process", ["Main menu", "Project manager", "Background processes"], lines)
            opts = [("List", "what is running"), ("Start", "new or saved command"), ("Stop", ""),
                    ("Restart", ""), ("View logs", "latest output"), ("Back", "")]
            idx = self.ui.select("Servers, bots and other long-running programs", opts, accent=accent,
                                 cancel_value=len(opts) - 1, icons=["☰", "▶", "■", "↻", "≣", "←"])
            if idx is None or idx == len(opts) - 1:
                return
            if idx == 0:
                self.cmd_ps()
            elif idx == 1:
                saved = [r for r in self.db.list_processes(self.project["id"]) if not is_alive(r["pid"], r["ident"])] \
                    if self.project else []
                pick = [(r["name"], r["command"][:40]) for r in saved] + [("＋ New process…", "")]
                choice = self.ui.select("Start which process?", pick, accent=accent)
                if choice is None:
                    continue
                if choice < len(saved):
                    self._run_tool("start_process", {"name": saved[choice]["name"]})
                else:
                    name = self.ui.ask("Name (e.g. telegram-bot)")
                    command = self.ui.ask("Command (e.g. python bot.py)") if name else None
                    if name and command:
                        self._run_tool("start_process", {"name": name, "command": command})
            elif idx == 2:
                name = self._pick_process("Stop which process?", running_only=True)
                if name:
                    self._run_tool("stop_process", {"name": name})
            elif idx == 3:
                name = self._pick_process("Restart which process?")
                if name:
                    self._run_tool("restart_process", {"name": name})
            elif idx == 4:
                self.cmd_logs("")

    # ================================================================ provider / model
    def _warn_missing_key(self):
        prov = self.providers.current
        if not prov.configured:
            self._notice(f"{prov.key_env} is not set. Add it in Settings → API keys.", "warn")

    def select_provider(self):
        names = self.providers.names()
        opts = []
        for n in names:
            p = self.providers.get(n)
            opts.append((p.label, ("key ● " if p.configured else "key ○ missing ") + f"· {self.providers.current_model(n)}"))
        cur = names.index(self.providers.current_name)
        if not self._in_chat():
            self.ui.begin_screen("main", ["Main menu", "AI provider"], self._status_lines())
        idx = self.ui.select("Which AI provider?", opts, default=cur)
        if idx is None:
            return
        self.providers.set_provider(names[idx])
        self._notice(f"Provider: {self.providers.current.label}")
        self._warn_missing_key()

    def select_model(self):
        prov = self.providers.current
        if not self._in_chat():
            self.ui.begin_screen("main", ["Main menu", "AI model"], self._status_lines())
        if not prov.configured:
            self.ui.warn(f"{prov.key_env} not set — showing suggested models (discovery needs a key).")
            models, warn = list(prov.fallback_models), None
        else:
            with thinking(self.ui.console, "Discovering models", self.settings.is_on("ui.animations")):
                models, warn = self.providers.discover_models()
            if warn:
                self.ui.warn(warn)
        opts = models + ["✎ Enter a model ID manually…"]
        choice = self.ui.filter_select(f"Model for {prov.label} (now: {self.providers.current_model()})", opts)
        if choice is None:
            return
        if choice == opts[-1]:
            mid = self.ui.ask("Model ID")
            if not mid:
                return
            choice = mid
        self.providers.set_model(choice)
        self._notice(f"Model: {choice}")

    # ================================================================ web research
    def _do_search(self, query: str):
        ctx = ToolContext(root=Path.cwd(), approve=lambda *a: False, backup_dir=DATA_DIR / "backups",
                          search_fallback=self.settings.get("search.fallback"))
        try:
            with thinking(self.ui.console, f"Searching: {query}", self.settings.is_on("ui.animations")):
                results, provider = webtool.search(ctx, query)
        except Exception as e:
            self.ui.error(str(e))
            return None
        if not results:
            self.ui.info("No results.")
            return None
        self.ui.table(f"Results via {provider}", ["#", "Title", "URL"],
                      [[i, r["title"][:70], r["url"][:60]] for i, r in enumerate(results, 1)], [3, 40, 40])
        for i, r in enumerate(results, 1):
            if r["snippet"]:
                self.ui.print(Text.assemble((f"{i}. ", f"bold {CYAN}"), (r["snippet"][:220], DIM)))
        return results, ctx

    def web_research(self):
        while True:
            self.ui.begin_screen("main", ["Main menu", "Web research"], self._status_lines())
            q = self.ui.ask("Research query (blank to go back)")
            if not q:
                return
            out = self._do_search(q)
            if not out:
                continue
            results, ctx = out
            while True:
                idx = self.ui.select("Next", ["Summarise with AI", "Read a result", "New search", "Back"], cancel_value=3)
                if idx == 0:
                    self._summarise(q, results)
                elif idx == 1:
                    ridx = self.ui.select("Which result?", [(r["title"][:60], r["url"][:50]) for r in results])
                    if ridx is not None and results[ridx]["url"]:
                        try:
                            text = webtool.web_fetch(ctx, {"url": results[ridx]["url"]})
                            self.ui.panel(Text(text[:3000]), results[ridx]["title"][:60])
                        except Exception as e:
                            self.ui.error(str(e))
                elif idx == 2:
                    break
                else:
                    return

    def _summarise(self, query: str, results: list[dict]):
        prov = self.providers.current
        if not prov.configured:
            self.ui.error(f"{prov.key_env} is not set; cannot summarise.")
            return
        material = "\n".join(f"[{i}] {r['title']} ({r['url']}): {r['snippet']}" for i, r in enumerate(results, 1))
        msgs = [{"role": "system", "content": "You are a concise technical research assistant. Cite sources as [n]."},
                {"role": "user", "content": f"Question: {query}\n\nSearch results:\n{material}\n\nAnswer concisely."}]
        try:
            with thinking(self.ui.console, "Summarising", self.settings.is_on("ui.animations")):
                text = prov.chat(msgs, self.providers.current_model(), stream=False)
            self.ui.markdown(text)
        except ProviderError as e:
            self.ui.error(str(e))

    # ================================================================ project manager
    def _project_card(self) -> list[Text]:
        p = self.project
        if not p:
            return [Text("No project open — use “Open project” or “Create project” first.", style=YELLOW)]
        info = {"files": "?"}
        try:
            info = inspect_project(Path(p["path"]), max_tree=0)
        except OSError:
            pass
        branch = ""
        if shutil.which("git") and (Path(p["path"]) / ".git").exists():
            from tools.terminal import run_process
            code, out, _ = run_process("git rev-parse --abbrev-ref HEAD", p["path"], 5)
            branch = out.strip() if code == 0 else ""
        procs = running_count(self.db, p["id"], all_projects=False)
        l1 = Text.assemble(("Project  ", DIM), (p["name"], f"bold {MAGENTA}"))
        l2 = Text.assemble(("Folder   ", DIM), (short_path(p["path"], 40), CYAN))
        l3 = Text.assemble(("Files    ", DIM), (str(info["files"]), CYAN),
                           (f"   branch {branch}" if branch else "", DIM),
                           (f"   ⚙ {procs} running" if procs else "", f"bold {GREEN}"))
        return [l1, l2, l3]

    def project_info(self):
        if not self.project:
            self.ui.warn("No project open.")
            return
        info = inspect_project(Path(self.project["path"]))
        self.ui.table(f"Project · {self.project['name']}", ["Item", "Value"], [
            ["Path", self.project["path"]], ["Description", self.project["description"] or "-"],
            ["Files", info["files"]], ["Languages", ", ".join(f"{k} ({v})" for k, v in info["languages"].items()) or "-"],
            ["Key files", ", ".join(info["key_files"]) or "-"], ["Created", fmt_time(self.project["created_at"])]])
        if info["tree"]:
            self.ui.panel(Text("\n".join(info["tree"][:40])), "Structure")

    def project_manager(self):
        opts = [("Project info", "languages · files · structure"), ("All projects", "list everything"),
                ("Switch project", ""), ("Plan & task progress", ""), ("Git status", ""), ("Run tests", ""),
                ("Background processes", "servers · bots · logs"), ("Rename project", ""),
                ("Remove from list", "files stay on disk"), ("Delete project files", "permanent"), ("Back", "")]
        icons = ["ⓘ", "☰", "⇄", "✓", "⎇", "▶", "⚙", "✎", "−", "✖", "←"]
        needs_project = {0, 3, 4, 5, 6, 7, 8, 9}
        while True:
            accent = self.ui.begin_screen("project", ["Main menu", "Project manager"], self._project_card())
            idx = self.ui.select("Manage the current project", opts, accent=accent, cancel_value=len(opts) - 1,
                                 icons=icons)
            if idx is None or idx == len(opts) - 1:
                return None
            if idx in needs_project and not self.project:
                self.ui.flash("Open a project first.", "warn")
                continue
            if idx == 0:
                self.project_info()
            elif idx == 1:
                self._list_projects()
            elif idx == 2:
                if self.open_project(offer_chat=False) and self._in_chat():
                    return "switch"
            elif idx == 3:
                if not self.session_id:
                    latest = self.db.latest_session(self.project["id"])
                    self.session_id = latest["id"] if latest else None
                self.show_tasks()
            elif idx == 4:
                self.cmd_git()
            elif idx == 5:
                self.cmd_test()
            elif idx == 6:
                self.processes_menu()
            elif idx == 7:
                new = slugify(self.ui.ask("New name") or "")
                if new and not self.db.get_project(new):
                    self.db.rename_project(self.project["id"], new)
                    self.project = self.db.get_project(new)
                    self.ui.flash(f"Renamed to {new} (folder unchanged).")
                elif new:
                    self.ui.error("That name is taken.")
            elif idx == 8:
                if self.ui.confirm(f"Remove '{self.project['name']}' from CodeDroid? Files stay on disk.", False):
                    self.db.delete_project(self.project["id"])
                    self.project = None
                    self.session_id = None
                    self.ui.flash("Removed from the list.")
            elif idx == 9:
                self._delete_project_files()

    def _delete_project_files(self):
        p = self.project
        path = Path(p["path"])
        if not path.is_dir():
            self.ui.warn("Directory does not exist.")
            return
        if not self.ui.confirm(f"PERMANENTLY delete {path} and everything in it?", False):
            return
        typed = self.ui.ask(f"Type the project name '{p['name']}' to confirm")
        if typed != p["name"]:
            self.ui.warn("Name did not match. Nothing deleted.")
            return
        for r in self.db.list_processes(p["id"]):
            if is_alive(r["pid"], r["ident"]):
                from tools.processes import _terminate
                _terminate(r["pid"])
        backup = DATA_DIR / "backups" / f"deleted-project-{p['name']}-{int(time.time())}"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(path, backup, symlinks=True, ignore_dangling_symlinks=True)
        shutil.rmtree(path)
        self.db.delete_project(p["id"])
        self.project = None
        self.session_id = None
        self.ui.flash(f"Deleted. A copy was saved to {short_path(str(backup))}")

    # ================================================================ history
    def history_menu(self):
        while True:
            sessions = self.db.list_sessions(limit=40)
            if not sessions:
                self.ui.info("No conversations yet.")
                return None
            if not self._in_chat():
                self.ui.begin_screen("history", ["Main menu", "History"],
                                     [Text(f"{len(sessions)} saved conversation(s). Pick one to resume or inspect.", style=DIM)])
            opts = [((s["title"] or "untitled")[:46],
                     f"{s['project_name'] or '-'} · {s['n_messages']} msgs · {fmt_time(s['updated_at'])}") for s in sessions]
            idx = self.ui.select("Conversations", opts, accent="#9d7bff")
            if idx is None:
                return None
            s = sessions[idx]
            act = self.ui.select(f"#{s['id']} {s['title'] or 'untitled'}",
                                 ["Resume", "View transcript", "View agent actions", "Delete", "Back"],
                                 cancel_value=4, accent="#9d7bff")
            if act == 0:
                return self._resume_session(s)
            if act == 1:
                self._show_transcript(self.db.get_messages(s["id"]))
                self.ui.pause()
                self.ui.dirty = False
            elif act == 2:
                runs = list(reversed(self.db.list_runs(s["id"], 40)))
                self.ui.table("Agent actions", ["Step", "Tool", "OK", "Output"],
                              [[r["step"], r["name"], "✔" if r["ok"] else "✘", (r["output"] or "")[:60].replace("\n", " ")]
                               for r in runs] or [["-", "-", "-", "no actions recorded"]])
                self.ui.pause()
                self.ui.dirty = False
            elif act == 3 and self.ui.confirm("Delete this conversation?", False):
                self.db.delete_session(s["id"])
                if self.session_id == s["id"]:
                    self.session_id = None
                self.ui.flash("Conversation deleted.")

    def _resume_session(self, s: dict):
        if s["project_id"]:
            p = self.db.get_project(s["project_id"])
            if p:
                self.project = p
                self.db.touch_project(p["id"])
        if not self.project:
            self.ui.warn("This conversation's project no longer exists; pick a project to continue.")
            if not self._ensure_project():
                return None
        if self._in_chat():
            self._pending_resume = s["id"]
            return "switch"
        return self._start_chat(s["id"])

    def _show_transcript(self, msgs: list[dict]):
        from .ui import strip_tool_blocks
        for m in msgs:
            who, color = ("you", MAGENTA) if m["role"] == "user" else ("codedroid", CYAN)
            body = m["content"]
            if m["role"] == "assistant":
                calls = len(re.findall(r"```tool", body))
                body = strip_tool_blocks(body) or "(tool calls)"
                if calls:
                    body += f"\n[{calls} tool call(s)]"
            elif body.startswith("Tool `"):
                who, color = "tool", BLUE
            self.ui.panel(Text(body[:900] + ("…" if len(body) > 900 else "")), who, border=color)

    # ================================================================ settings
    def _setting_display(self, key: str) -> str:
        v = self.settings.get(key)
        if key == "agent.max_steps":
            return "unlimited" if v in ("0", "", None) else v
        return v

    def settings_menu(self):
        while True:
            extra = [("API keys", "set / check"), ("Reset settings", "back to defaults"),
                     ("⚠ Hard reset", "erase EVERYTHING"), ("Back", "")]
            opts = [(label, self._setting_display(key)) for key, label, _k, _r in SETTING_ROWS] + extra
            accent = self.ui.begin_screen("settings", ["Main menu", "Settings"],
                                          [Text("Pick a setting to change it. Changes apply immediately.", style=DIM)])
            idx = self.ui.select("Settings", opts, accent=accent, cancel_value=len(opts) - 1)
            n = len(SETTING_ROWS)
            if idx is None or idx == len(opts) - 1:
                return None
            if idx < n:
                self._edit_setting(SETTING_ROWS[idx])
            elif idx == n:
                self._api_keys_menu()
            elif idx == n + 1:
                if self.ui.confirm("Reset all settings to defaults? (keys, projects and history are kept)", False):
                    for k in cfg.DEFAULT_SETTINGS:
                        self.db._exec("DELETE FROM preferences WHERE key=?", (k,))
                    self.providers.refresh()
                    self.ui.flash("Settings reset.")
            elif idx == n + 2:
                if self.hard_reset_flow():
                    return "menu"

    def _edit_setting(self, row):
        key, label, kind, spec = row
        if kind == "choice":
            cur = spec.index(self.settings.get(key)) if self.settings.get(key) in spec else 0
            i = self.ui.select(label, spec, default=cur, accent=BLUE)
            if i is not None:
                self.settings.set(key, spec[i])
                self.ui.flash(f"{label} = {spec[i]}")
            return
        lo, hi = spec
        hint = "0 = unlimited, any whole number" if key == "agent.max_steps" else f"whole number ≥ {lo}"
        raw = self.ui.ask(f"{label} ({hint})", default=self._setting_display(key))
        if raw is None:
            return
        raw = raw.strip().lower().replace(",", "").replace("_", "")
        if key == "agent.max_steps" and raw in ("unlimited", "inf", "infinite", "∞", "none", "no limit"):
            raw = "0"
        try:
            val = int(raw)
            if not lo <= val <= hi:
                raise ValueError
        except ValueError:
            self.ui.error(f"Enter a whole number" + (" (0 = unlimited)." if key == "agent.max_steps" else f" of at least {lo}."))
            return
        self.settings.set(key, str(val))
        self.ui.flash(f"{label} = {'unlimited' if key == 'agent.max_steps' and val == 0 else val}")

    def _api_keys_menu(self):
        while True:
            opts = [(k, mask(get_key(k))) for k in KEY_NAMES] + [("Back", "")]
            accent = self.ui.begin_screen("settings", ["Main menu", "Settings", "API keys"],
                                          [Text(f"Saved to {short_path(str(DATA_DIR / '.env'))} and kept across restarts.", style=DIM)])
            idx = self.ui.select("Choose a key to set or replace", opts, accent=accent, cancel_value=len(opts) - 1)
            if idx is None or idx == len(opts) - 1:
                return
            name = KEY_NAMES[idx]
            val = self.ui.ask(f"Paste {name} (input hidden, blank = cancel)", secret=True)
            if val:
                try:
                    path = cfg.save_key(name, val)
                    self.providers.refresh()
                    self.ui.flash(f"{name} saved to {short_path(str(path))}")
                except (ValueError, OSError) as e:
                    self.ui.error(str(e))

    # ================================================================ hard reset
    def hard_reset_flow(self) -> bool:
        """Permanently erase everything. Returns True if a reset was performed."""
        targets = reset_mod.plan()
        running = running_count(self.db)
        rows = [[t.label, short_path(str(t.path), 36),
                 f"{t.files} files · {reset_mod.human_size(t.size)}" if not t.problem else f"SKIPPED: {t.problem}"]
                for t in targets]
        lines = [Text("This permanently deletes ALL of the following. There is no undo, no trash and no backup:",
                      style=f"bold {RED}")]
        self.ui.begin_screen("danger", ["Settings", "Hard reset"], lines)
        self.ui.table("Will be erased", ["What", "Where", "Size"], rows)
        self.ui.print(Text("Also erased: saved API keys, chat history, backups, logs, settings."
                           + (f" {running} running background process(es) will be stopped." if running else "")
                           + "\nThe CodeDroid program itself stays installed.", style=DIM))
        if not any(not t.problem for t in targets):
            self.ui.error("Nothing can be safely erased with the current folder settings.")
            return False
        if not self.ui.confirm("Erase everything?", default=False):
            self.ui.flash("Hard reset cancelled.", "warn")
            self.ui.dirty = False
            return False
        word = self.ui.ask("Type RESET (capitals) to confirm")
        if word != "RESET":
            self.ui.flash("Hard reset cancelled — confirmation did not match.", "warn")
            self.ui.dirty = False
            return False
        stopped = stop_all(self.db)
        db_path = self.db.path
        self.db.close()
        report = reset_mod.hard_reset(targets)
        new_db = Database(db_path)
        self._rewire_db(new_db)
        self.project = None
        self.session_id = None
        self._pending_resume = None
        self.runner.session_auto_edits = False
        self.ui.dirty = False
        if report.errors:
            self.ui.flash("Reset finished with problems: " + "; ".join(report.errors), "warn")
        else:
            self.ui.flash(f"CodeDroid was reset: {len(report.deleted)} location(s) erased"
                          + (f", {stopped} process(es) stopped" if stopped else "") + ". Add your API keys again in Settings.")
        return True
