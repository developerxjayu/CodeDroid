"""CodeDroid interactive application: main menu, sub-menus, slash commands, chat loop."""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

from rich.markdown import Markdown
from rich.text import Text

from config import settings as cfg
from config.settings import APP_NAME, DATA_DIR, KEY_NAMES, PROJECTS_DIR, TAGLINE, VERSION, Settings, get_key, mask
from database.db import Database
from providers.base import ProviderError
from providers.manager import ProviderManager
from tools import web as webtool
from tools.base import ToolContext
from tools.project import inspect_project
from tools.testing import run_tests

from .animations import boot_sequence, thinking
from .runner import AgentRunner
from .theme import BLUE, CYAN, DIM, MAGENTA, PT_STYLE
from .ui import UI

MAIN_MENU = [
    ("New Coding Session", "start the agent"),
    ("Create Project", "new workspace"),
    ("Open Project", "switch / resume"),
    ("Select AI Provider", "NVIDIA NIM · Gemini"),
    ("Select AI Model", "discover or type an ID"),
    ("Web Research", "Tavily search"),
    ("Project Manager", "files · git · tests"),
    ("Conversation History", "resume sessions"),
    ("Settings", "agent · UI · API keys"),
    ("Help", "commands & shortcuts"),
    ("Exit", ""),
]

SLASH_COMMANDS = {
    "/help": "show help", "/model": "switch model  (/model <id>)", "/provider": "switch provider  (/provider <name>)",
    "/project": "project menu  (/project list|new <name>|open <name>|info)", "/search": "web search  (/search <query>)",
    "/test": "run project tests", "/history": "conversation history", "/settings": "settings menu",
    "/tasks": "show plan & progress", "/status": "show provider/model/project", "/git": "git status",
    "/new": "start a fresh session", "/clear": "clear the screen", "/menu": "back to main menu",
    "/quit": "exit CodeDroid",
}

HELP_MD = """\
## Main menu
Use **↑/↓** (or `j`/`k`), **Enter**, number keys **1-9**, **Esc/q** to go back.

## In a coding session
Type a request in plain English, e.g. *"create a flask todo app with tests"*.
CodeDroid plans, writes files, runs commands, fixes errors and reports back.
File edits show a diff and a backup is made first. Destructive commands always ask.
**Ctrl+C** cancels a running task.

## Slash commands
""" + "\n".join(f"- `{k}` — {v}" for k, v in SLASH_COMMANDS.items()) + """

## Shortcuts (chat prompt)
`F1` help · `F2` model · `F3` provider · `F4` project · `F5` history · `F10` main menu · `Ctrl+L` clear · `Ctrl+D` leave chat

## API keys
Set `NVIDIA_API_KEY`, `GEMINI_API_KEY`, `TAVILY_API_KEY` in your environment or `.env`
(or Settings → API keys). Keys are never shown or stored in the database.
"""

SETTING_CHOICES = {
    "agent.auto_approve": ["off", "edits", "all"],
    "agent.planning": ["on", "off"],
    "search.fallback": ["duckduckgo", "none"],
    "ui.animations": ["on", "off"],
    "ui.stream": ["on", "off"],
}
SETTING_INTS = {"agent.max_steps": (1, 100), "agent.max_retries": (0, 10), "agent.command_timeout": (5, 900)}


def slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")
    return s[:60]


def fmt_time(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "-"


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
        self._pending_project: dict | None = None
        self._pending_resume: int | None = None
        self._injected_command: str | None = None

    # ================================================================ boot
    def boot(self):
        steps = [("Loading configuration", lambda: cfg.load_env()),
                 ("Initialising database", lambda: self.db.init()),
                 ("Mounting providers", lambda: self.providers.refresh()),
                 ("Checking toolchain", lambda: shutil.which("git"))]
        boot_sequence(self.ui.console, steps, VERSION, TAGLINE,
                      animate=self.boot_animation and self.settings.is_on("ui.animations"))
        self._key_status_line()

    def _key_status_line(self):
        parts = []
        for k in KEY_NAMES:
            parts.append(f"[{'cd.ok' if get_key(k) else 'cd.warn'}]{k.split('_')[0].lower()} "
                         f"{'●' if get_key(k) else '○'}[/]")
        self.ui.print("  ".join(parts) + "  [cd.dim](○ = key missing)[/]\n")

    # ================================================================ main loop
    def run(self):
        self.boot()
        actions = [self.new_session, self.create_project, self.open_project, self.select_provider,
                   self.select_model, self.web_research, self.project_manager, self.history_menu,
                   self.settings_menu, self.show_help]
        while True:
            if self.ui.eof:
                return
            self.ui.print(self._status_text())
            idx = self.ui.select("MAIN MENU", MAIN_MENU, cancel_value=len(MAIN_MENU) - 1)
            if self.ui.eof:
                return
            if idx is None or idx == len(MAIN_MENU) - 1:
                if self.ui.confirm("Exit CodeDroid?", default=True):
                    self.ui.print(Text("Goodbye. Build. Execute. Evolve.", style=f"bold {MAGENTA}"))
                    return
                continue
            try:
                result = actions[idx]()
            except KeyboardInterrupt:
                self.ui.warn("Interrupted.")
                result = None
            except Exception as e:  # menu actions must never crash the app
                self.ui.error(f"{e.__class__.__name__}: {e}")
                result = None
            if result == "quit":
                self.ui.print(Text("Goodbye. Build. Execute. Evolve.", style=f"bold {MAGENTA}"))
                return

    def _status_text(self) -> Text:
        t = Text()
        t.append(" ◈ ", style=f"bold {MAGENTA}")
        t.append(f"{self.providers.current.label} ", style=f"bold {CYAN}")
        t.append(f"· {self.providers.current_model()} ", style=DIM)
        t.append(f"· project: {self.project['name'] if self.project else 'none'}", style=f"bold {BLUE}")
        return t

    # ================================================================ projects
    def _projects_root(self) -> Path:
        PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
        return PROJECTS_DIR

    def create_project(self, name: str | None = None, description: str | None = None) -> dict | None:
        if name is None:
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
        self.ui.ok(f"Project '{slug}' created at {path}")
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
            opts = [(p["name"], f"{fmt_time(p['last_opened'])} · {p['path']}") for p in projects]
            idx = self.ui.select("OPEN PROJECT", opts)
            if idx is None:
                return None
            p = projects[idx]
        if not Path(p["path"]).is_dir():
            self.ui.warn(f"Directory {p['path']} is missing; recreating it.")
            Path(p["path"]).mkdir(parents=True, exist_ok=True)
        self.project = p
        self.db.touch_project(p["id"])
        self.ui.ok(f"Opened project '{p['name']}'")
        latest = self.db.latest_session(p["id"])
        if latest and name is None and offer_chat:
            idx = self.ui.select(f"Last session: “{latest['title'] or 'untitled'}” ({fmt_time(latest['updated_at'])})",
                                 ["Resume last session", "Start a new session", "Just open the project"], cancel_value=2)
            if idx == 0:
                return self._start_chat(latest["id"]) or p
            if idx == 1:
                return self._start_chat(self._new_session_id()) or p
        return p

    def _ensure_project(self) -> dict | None:
        if self.project:
            return self.project
        projects = self.db.list_projects()
        opts = [(p["name"], p["path"]) for p in projects] + [("＋ Create new project", ""), ("Scratch workspace", "quick experiments")]
        idx = self.ui.select("Choose a project for this session", opts)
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
            return result

    # ================================================================ chat
    def _prompt_message(self):
        name = self.project["name"] if self.project else "no-project"
        return [("class:prompt", "codedroid"), ("class:hint", f" ({name})"), ("class:prompt", " ❯ ")]

    def _toolbar(self):
        try:
            from prompt_toolkit.application import get_app
            width = get_app().output.get_size().columns
        except Exception:
            width = 80
        left = f" {self.providers.current.label} · {self.providers.current_model()} "
        keys = " F1 help F2 model F3 prov F4 proj F5 hist F10 menu " if width >= 100 else " F1 help · F10 menu "
        if width < 60:
            left = f" {self.providers.current_model().split('/')[-1][:24]} "
            keys = " F1 help "
        return [("class:toolbar", left), ("class:toolbar.sep", "│"), ("class:toolbar", keys)]

    def _read_input(self, session) -> str | None:
        if self._injected_command:
            cmd, self._injected_command = self._injected_command, None
            return cmd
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

        return PromptSession(
            history=FileHistory(str(DATA_DIR / "prompt_history")),
            completer=WordCompleter(list(SLASH_COMMANDS), ignore_case=True, sentence=True),
            complete_while_typing=True, key_bindings=kb, style=Style.from_dict(PT_STYLE))

    def chat_loop(self, session_id: int) -> str:
        self._chat_depth = getattr(self, "_chat_depth", 0) + 1
        try:
            return self._chat_loop(session_id)
        finally:
            self._chat_depth -= 1

    def _chat_loop(self, session_id: int) -> str:
        self.session_id = session_id
        self.ui.rule(f"SESSION #{session_id} · {self.project['name'] if self.project else 'no project'}")
        history = self.db.get_messages(session_id)
        if history:
            self.ui.info(f"Resumed session with {len(history)} messages. Last messages:")
            self._show_transcript(history[-4:])
        self.ui.print("[cd.dim]Describe what to build. Type / for commands, F1 for help, Ctrl+D to leave.[/]")
        session = self._make_prompt_session()
        while True:
            text = self._read_input(session)
            if text is None:
                return "menu"
            text = text.strip()
            if not text:
                continue
            if text.startswith("/"):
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
            "/help": lambda: self.show_help(), "/?": lambda: self.show_help(),
            "/model": lambda: self.cmd_model(arg), "/provider": lambda: self.cmd_provider(arg),
            "/project": lambda: self.cmd_project(arg), "/search": lambda: self.cmd_search(arg),
            "/test": lambda: self.cmd_test(), "/history": lambda: self.history_menu(),
            "/settings": lambda: self.settings_menu(), "/tasks": lambda: self.show_tasks(),
            "/status": lambda: self.show_status(), "/git": lambda: self.cmd_git(),
            "/new": lambda: self.cmd_new(), "/clear": lambda: self.ui.console.clear(),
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
        self.ui.panel(Markdown(HELP_MD), "CodeDroid Help", border=CYAN)
        self.ui.pause()

    def show_status(self):
        p = self.project
        rows = [["Provider", self.providers.current.label], ["Model", self.providers.current_model()],
                ["Project", f"{p['name']} ({p['path']})" if p else "none"],
                ["Session", str(self.session_id or "-")],
                ["Auto-approve", "edits (session)" if self.runner.session_auto_edits else self.settings.get("agent.auto_approve")]]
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
            self.ui.ok(f"Model set to {arg} ({self.providers.current.label}).")
        else:
            self.select_model()

    def cmd_provider(self, arg: str):
        if arg:
            self.providers.set_provider(arg)
            self.ui.ok(f"Provider set to {self.providers.current.label}; model {self.providers.current_model()}.")
            self._warn_missing_key()
        else:
            self.select_provider()

    def cmd_project(self, arg: str):
        sub, _, rest = arg.partition(" ")
        sub, rest = sub.lower(), rest.strip()
        if sub == "list":
            self._list_projects()
        elif sub == "new":
            if self.create_project(rest or None):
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

    def cmd_test(self):
        if not self.project:
            self.ui.error("Open a project first.")
            return
        ctx = self.runner.make_ctx(self.project)
        self.ui.info("Running project tests…")
        res = self.runner.registry.execute(ctx, "run_tests", {})
        self.runner._render_result({"name": "run_tests", "ok": res.ok, "output": res.output})

    def cmd_git(self):
        if not self.project:
            self.ui.error("Open a project first.")
            return
        res = self.runner.registry.execute(self.runner.make_ctx(self.project), "git_status", {})
        self.runner._render_result({"name": "git_status", "ok": res.ok, "output": res.output})

    # ================================================================ provider / model
    def _warn_missing_key(self):
        prov = self.providers.current
        if not prov.configured:
            self.ui.warn(f"{prov.key_env} is not set. Use Settings → API keys, or add it to .env.")

    def select_provider(self):
        names = self.providers.names()
        opts = []
        for n in names:
            p = self.providers.get(n)
            opts.append((p.label, ("key ● " if p.configured else "key ○ missing ") + f"· {self.providers.current_model(n)}"))
        cur = names.index(self.providers.current_name)
        idx = self.ui.select("SELECT AI PROVIDER", opts, default=cur)
        if idx is None:
            return
        self.providers.set_provider(names[idx])
        self.ui.ok(f"Provider: {self.providers.current.label}")
        self._warn_missing_key()

    def select_model(self):
        prov = self.providers.current
        self.ui.info(f"Provider: {prov.label} · current model: {self.providers.current_model()}")
        if not prov.configured:
            self.ui.warn(f"{prov.key_env} not set — showing suggested models (discovery needs a key).")
            models, warn = list(prov.fallback_models), None
        else:
            with thinking(self.ui.console, "Discovering models", self.settings.is_on("ui.animations")):
                models, warn = self.providers.discover_models()
            if warn:
                self.ui.warn(warn)
        opts = models + ["✎ Enter a model ID manually…"]
        choice = self.ui.filter_select("SELECT AI MODEL", opts)
        if choice is None:
            return
        if choice == opts[-1]:
            mid = self.ui.ask("Model ID")
            if not mid:
                return
            choice = mid
        self.providers.set_model(choice)
        self.ui.ok(f"Model: {choice}")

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
        while True:
            opts = ["Project info", "List all projects", "Switch project", "Plan & task progress", "Git status",
                    "Run tests", "Rename project", "Remove project from list", "Delete project files", "Back"]
            idx = self.ui.select(f"PROJECT MANAGER · {self.project['name'] if self.project else 'no project'}",
                                 opts, cancel_value=len(opts) - 1)
            if idx is None or idx == len(opts) - 1:
                return None
            needs_project = {0, 3, 4, 5, 6, 7, 8}
            if idx in needs_project and not self.project:
                self.ui.warn("Open a project first.")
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
                new = self.ui.ask("New name")
                new = slugify(new or "")
                if new and not self.db.get_project(new):
                    self.db.rename_project(self.project["id"], new)
                    self.project = self.db.get_project(new)
                    self.ui.ok(f"Renamed to {new} (directory unchanged).")
                elif new:
                    self.ui.error("That name is taken.")
            elif idx == 7:
                if self.ui.confirm(f"Remove '{self.project['name']}' from CodeDroid? Files stay on disk.", False):
                    self.db.delete_project(self.project["id"])
                    self.project = None
                    self.session_id = None
                    self.ui.ok("Removed from list.")
            elif idx == 8:
                self._delete_project_files()
            self.ui.pause()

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
        backup = DATA_DIR / "backups" / f"deleted-project-{p['name']}-{int(time.time())}"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(path, backup, symlinks=True, ignore_dangling_symlinks=True)
        shutil.rmtree(path)
        self.db.delete_project(p["id"])
        self.project = None
        self.session_id = None
        self.ui.ok(f"Deleted. A copy was saved to {backup}")

    # ================================================================ history
    def history_menu(self):
        while True:
            sessions = self.db.list_sessions(limit=40)
            if not sessions:
                self.ui.info("No conversations yet.")
                return None
            opts = [((s["title"] or "untitled")[:46],
                     f"{s['project_name'] or '-'} · {s['n_messages']} msgs · {fmt_time(s['updated_at'])}") for s in sessions]
            idx = self.ui.select("CONVERSATION HISTORY", opts)
            if idx is None:
                return None
            s = sessions[idx]
            act = self.ui.select(f"#{s['id']} {s['title'] or 'untitled'}",
                                 ["Resume", "View transcript", "View agent actions", "Delete", "Back"], cancel_value=4)
            if act == 0:
                return self._resume_session(s)
            if act == 1:
                self._show_transcript(self.db.get_messages(s["id"]))
                self.ui.pause()
            elif act == 2:
                runs = list(reversed(self.db.list_runs(s["id"], 40)))
                self.ui.table("Agent actions", ["Step", "Tool", "OK", "Output"],
                              [[r["step"], r["name"], "✔" if r["ok"] else "✘", (r["output"] or "")[:60].replace("\n", " ")]
                               for r in runs] or [["-", "-", "-", "no actions recorded"]])
                self.ui.pause()
            elif act == 3 and self.ui.confirm("Delete this conversation?", False):
                self.db.delete_session(s["id"])
                if self.session_id == s["id"]:
                    self.session_id = None
                self.ui.ok("Deleted.")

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
        if self.session_id is not None and self._in_chat():
            self._pending_resume = s["id"]
            return "switch"
        return self._start_chat(s["id"])

    def _in_chat(self) -> bool:
        return getattr(self, "_chat_depth", 0) > 0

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
    def settings_menu(self):
        while True:
            keys = list(cfg.DEFAULT_SETTINGS)
            keys = [k for k in keys if not k.startswith("model.") and k != "provider"]
            opts = [(k, self.settings.get(k)) for k in keys] + [("API keys", "set / check"), ("Reset to defaults", ""), ("Back", "")]
            idx = self.ui.select("SETTINGS", opts, cancel_value=len(opts) - 1)
            if idx is None or idx == len(opts) - 1:
                return None
            if idx == len(keys):
                self._api_keys_menu()
            elif idx == len(keys) + 1:
                if self.ui.confirm("Reset all settings to defaults?", False):
                    for k in cfg.DEFAULT_SETTINGS:
                        self.db._exec("DELETE FROM preferences WHERE key=?", (k,))
                    self.providers.refresh()
                    self.ui.ok("Settings reset.")
            else:
                self._edit_setting(keys[idx])

    def _edit_setting(self, key: str):
        if key in SETTING_CHOICES:
            choices = SETTING_CHOICES[key]
            cur = choices.index(self.settings.get(key)) if self.settings.get(key) in choices else 0
            i = self.ui.select(key, choices, default=cur)
            if i is not None:
                self.settings.set(key, choices[i])
                self.ui.ok(f"{key} = {choices[i]}")
        elif key in SETTING_INTS:
            lo, hi = SETTING_INTS[key]
            raw = self.ui.ask(f"{key} ({lo}-{hi})", default=self.settings.get(key))
            if raw is None:
                return
            try:
                val = int(raw)
                if not lo <= val <= hi:
                    raise ValueError
            except ValueError:
                self.ui.error(f"Enter a whole number between {lo} and {hi}.")
                return
            self.settings.set(key, str(val))
            self.ui.ok(f"{key} = {val}")

    def _api_keys_menu(self):
        while True:
            opts = [(k, mask(get_key(k))) for k in KEY_NAMES] + [("Back", "")]
            idx = self.ui.select("API KEYS  (stored in ~/.codedroid/.env, chmod 600)", opts, cancel_value=len(opts) - 1)
            if idx is None or idx == len(opts) - 1:
                return
            name = KEY_NAMES[idx]
            val = self.ui.ask(f"Paste {name} (input hidden, blank = cancel)", secret=True)
            if val:
                try:
                    path = cfg.save_key(name, val)
                    self.providers.refresh()
                    self.ui.ok(f"{name} saved to {path}")
                except (ValueError, OSError) as e:
                    self.ui.error(str(e))
