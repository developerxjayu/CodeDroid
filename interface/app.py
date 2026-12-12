"""CodeDroid interactive application: main menu, sub-menus, slash commands, chat loop."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from rich.markdown import Markdown
from rich.text import Text

from config import reset as reset_mod
from config import settings as cfg
from config.settings import (DATA_DIR, EFFORT_LEVELS, KEY_NAMES, PROJECTS_DIR, TAGLINE, VERSION, Settings, get_key,
                             mask, normalize_effort)
from database.db import Database
from providers.base import ProviderError
from providers.manager import ProviderManager
from tools import web as webtool
from tools.base import ToolContext
from tools.processes import is_alive, running_count, stop_all
from tools.project import inspect_project

from .animations import boot_sequence, thinking
from .runner import AgentRunner
from .theme import DIM, EDGE, GREEN, GREY, PT_STYLE, RED, WHITE, YELLOW
from .blocks import Block, block_lines, blocks_pt, toggle_all
from .turn import Box, layout, print_static, print_user_box, to_pt
from .ui import GoHome, UI, justify

HOME_MENU = [("Chat", "quick conversations"), ("Projects", "workspaces, sessions, files"),
             ("Settings", "provider, model, keys, search"), ("Exit", "")]
MAIN_MENU = HOME_MENU                     # kept for older imports
HOME_LABELS = [m[0] for m in HOME_MENU]
PROJECT_MENU = [("Sessions", "old and new"), ("Files", "browse and edit"), ("Settings", "this project"),
                ("Back", "")]
PROJECT_LABELS = [m[0] for m in PROJECT_MENU]
SCRATCH = "scratch"                       # workspace that backs the Chat section
HIDDEN_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache"}

SLASH_COMMANDS = {
    "/help": "show help", "/model": "switch model  (/model <id>)", "/provider": "switch provider  (/provider <name>)",
    "/effort": "how hard the agent works  (// opens the list, or /effort low|medium|high|max)",
    "/project": "project menu  (/project list|new <name>|open <name>|info)", "/search": "web search  (/search <query>)",
    "/test": "run project tests", "/history": "conversation history", "/settings": "settings menu",
    "/ps": "list background processes", "/start": "start a background process  (/start <name> [command])",
    "/stop": "stop a background process  (/stop <name>|all)", "/logs": "show process output  (/logs <name>)",
    "/tasks": "show plan & progress", "/status": "show provider/model/project", "/git": "git status",
    "/new": "start a fresh session", "/clear": "clear the screen", "/expand": "print the last run's details (thinking, command output) in full", "/menu": "back to the home menu", "/exit": "leave this chat",
    "/quit": "exit CodeDroid",
}

HELP_MD = """\
## Moving around
The home screen is a 2x2 menu: **Chat · Projects · Settings · Exit**. Use the arrow keys (or `h j k l`), **Enter**,
or just tap a button. **Esc / q** goes back one level.
- **Chat** — old chats and a *New chat* button (a scratch workspace).
- **Projects** — old projects and *New project*. Open one for **Sessions · Files · Settings**.
- **Settings** — global: provider, model, API keys, web search, agent options, reset, help.

## Touch & back navigation
Every menu has a button row under it: **← Back** (one level up) and, inside a section, **⌂ Home** (straight to the
home menu). Text prompts have **✗ Cancel**. In a chat the toolbar has **← Back · ⌂ Home · ? Help**.
Keyboard: **Esc**, **q** or **Backspace** go back. Turn the buttons off in *Settings → Touch buttons*.

## Details blocks
Thinking, the plan and command output sit in collapsible blocks above the prompt: **▶ closed, ▼ open**.
Tap a header (or press **F6** for all) to open or close it. `/expand` prints the last run's details in full.
*Settings → Details blocks* chooses whether they start collapsed or expanded.

## In a coding session
Type a request in plain English, e.g. *"create a flask todo app with tests"*. CodeDroid plans, writes files,
runs commands, fixes errors and reports back. Greetings and simple questions get a direct answer.
- **Enter** sends. **Pasted text stays together** (many lines = one message).
- **Alt+Enter** or **Ctrl+J** inserts a new line by hand. **Ctrl+C** cancels a running task.
- File edits show a diff and a backup is made first. Destructive commands always ask.
- Servers and bots run in the background: say *"start the telegram bot"* / *"stop the telegram bot"*.

## Effort
Type **//** (two slashes) to pick how hard the agent works on this chat: **low · medium · high · max**.
Low skips the planning step and keeps replies short; high and max inspect first and verify by running the result.
The default for new chats is *Settings → Default effort*. `//high` or `/effort high` sets it directly.

## Slash commands
""" + "\n".join(f"- `{k}` — {v}" for k, v in SLASH_COMMANDS.items()) + """

## Shortcuts (chat prompt)
`F1` help · `F6` details · `F2` model · `F3` provider · `F4` project · `F5` history · `F10` main menu · `Ctrl+L` clear · `Ctrl+D` leave chat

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
    ("agent.tool_mode", "Tool calling", "choice", ["auto", "native", "text"]),
    ("agent.context_tokens", "Context tokens (0 = auto)", "int", (0, 10 ** 8)),
    ("agent.max_minutes", "Max minutes per task (0 = no limit)", "int", (0, 10 ** 6)),
    ("agent.planning", "Plan tasks first", "choice", ["on", "off"]),
    ("agent.effort", "Default effort", "choice", list(EFFORT_LEVELS)),
    ("agent.command_timeout", "Command timeout (sec)", "int", (5, 86400)),
    ("agent.auto_approve", "Auto-approve", "choice", ["off", "edits", "all"]),
    ("ui.show_reasoning", "Show reasoning", "choice", ["on", "off"]),
    ("ui.blocks", "Details blocks", "choice", ["collapsed", "expanded"]),
    ("ui.touch", "Touch buttons", "choice", ["on", "off"]),
    ("ui.stream", "Live streaming", "choice", ["on", "off"]),
    ("ui.animations", "Animations", "choice", ["on", "off"]),
    ("search.fallback", "Search fallback", "choice", ["duckduckgo", "none"]),
]
PASTE_GAP = 0.04   # seconds; an Enter this soon after typing is part of a paste, not a submit


def _make_chat_completer():
    """`/` lists the commands, `//` lists the effort levels (each with a one-line description)."""
    from prompt_toolkit.completion import Completer, Completion

    class ChatCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if "\n" in text or not text.startswith("/"):
                return
            low = text.lower()
            if low.startswith("//"):
                word = low[2:]
                for level, desc in EFFORT_LEVELS.items():
                    if level.startswith(word):
                        yield Completion("//" + level, start_position=-len(text), display="//" + level,
                                         display_meta=desc)
                return
            for cmd, desc in SLASH_COMMANDS.items():
                if cmd.startswith(low):
                    yield Completion(cmd, start_position=-len(text), display=cmd, display_meta=desc.split("  (")[0])

    return ChatCompleter()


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
        self.ui.mouse = self.settings.is_on("ui.touch")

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
        """Two status lines under the banner: AI + clock, then project + key / process state."""
        width = min(self.ui.console.size.width, 140)
        prov = self.providers.current
        model = self.providers.current_model()
        room = max(width - 40, 12)
        model = model if len(model) <= room else "…" + model[-(room - 1):]
        l1 = Text.assemble(("[◉] ", GREY), (prov.label, f"bold {WHITE}"), ("  ·  ", DIM), (model, GREY))
        clock = Text(time.strftime("%a %d %b %Y · %I:%M %p"), style=DIM)
        if self.project and self.project["name"] != SCRATCH:
            where = short_path(self.project["path"], max(width - len(self.project["name"]) - 44, 8))
            l2 = Text.assemble(("[▤] ", GREY), (self.project["name"], f"bold {WHITE}"), ("  " + where, DIM))
        else:
            l2 = Text.assemble(("[▤] ", GREY), ("no project open", DIM))
        keys = Text()
        for k in KEY_NAMES:
            ok = bool(get_key(k))
            keys.append(f"{k.split('_')[0].lower()} {'●' if ok else '○'}  ", style=GREEN if ok else YELLOW)
        n = running_count(self.db)
        if n:
            keys.append(f"⚙ {n}", style=f"bold {GREEN}")
        return [justify(l1, clock, width), justify(l2, keys, width)]

    def _home_screen(self, active: int | None = None, banner: bool = True, crumbs: list[str] | None = None):
        """Banner + status + (static) 2x2 menu with `active` inverted. The panel goes underneath."""
        menu = ("MENU", HOME_LABELS, active) if active is not None else None
        return self.ui.begin_screen("home", crumbs or ["Home"], self._status_lines(), banner=banner, menu=menu)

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
        sections = [self.chat_panel, self.projects_panel, self.settings_menu]
        exit_idx = len(HOME_MENU) - 1
        last = 0
        while True:
            if self.ui.eof:
                return
            self._home_screen()
            idx = self.ui.grid_select("MENU", HOME_MENU, default=last, cancel_value=exit_idx)
            if self.ui.eof:
                return
            if idx is None or idx == exit_idx:
                if self.ui.confirm("Exit CodeDroid?", default=True):
                    self._goodbye()
                    return
                continue
            last = idx
            self.ui.can_home = True                      # sections get a touch "⌂ Home" button
            try:
                result = sections[idx]()
            except GoHome:
                result = None
            except KeyboardInterrupt:
                self.ui.warn("Interrupted.")
                result = None
            except Exception as e:  # menu actions must never crash the app
                self.ui.error(f"{e.__class__.__name__}: {e}")
                result = None
            finally:
                self.ui.can_home = False
                self.ui.defer_blocks = False
            if result == "quit":
                self._goodbye()
                return

    def _goodbye(self):
        n = running_count(self.db)
        if n:
            self.ui.print(Text(f"{n} background process(es) keep running. Manage them in Projects → Settings → Background processes.",
                               style=DIM))
        self.ui.print(Text("Goodbye. Build. Execute. Evolve.", style=f"bold {WHITE}"))

    # ================================================================ projects
    def _projects_root(self) -> Path:
        PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
        return PROJECTS_DIR

    def create_project(self, name: str | None = None, description: str | None = None) -> dict | None:
        if name is None:
            self.ui.begin_screen("project", ["Projects", "New project"], self._status_lines())
            name = self.ui.ask("Project name")
        if not name:
            return None
        slug = slugify(name)
        if not slug:
            self.ui.error("Project name must contain letters or digits.")
            return None
        if self.db.get_project(slug):
            self.ui.error(f"A project named '{slug}' already exists. Open it from Projects instead.")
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
            self.ui.begin_screen("project", ["Projects", "Open project"], self._status_lines())
            opts = [(p["name"], f"{fmt_time(p['last_opened'])} · {short_path(p['path'], 30)}") for p in projects]
            idx = self.ui.select("Which project?", opts, accent=WHITE)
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
                                 cancel_value=2, accent=WHITE)
            if idx == 0:
                return self._start_chat(latest["id"]) or p
            if idx == 1:
                return self._start_chat(self._new_session_id()) or p
        return p

    def _scratch_project(self) -> dict:
        """The hidden workspace behind the Chat section."""
        p = self.db.get_project(SCRATCH)
        if p:
            return p
        path = self._projects_root() / SCRATCH
        path.mkdir(parents=True, exist_ok=True)
        return self.db.get_project(self.db.create_project(SCRATCH, str(path), "Scratch workspace"))

    # ================================================================ sessions
    def _new_session_id(self, project: dict | None = None) -> int:
        project = project or self.project
        return self.db.create_session(project["id"] if project else None,
                                      self.providers.current_name, self.providers.current_model())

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

    # ================================================================ navigation panels
    @staticmethod
    def _session_row(s: dict, with_project: bool = False) -> tuple[str, str]:
        hint = f"{s['n_messages']} msgs · {fmt_time(s['updated_at'])}"
        if with_project:
            hint = f"{s['project_name'] or '-'} · " + hint
        return ((s["title"] or "untitled")[:60], hint)

    def _open_chat_session(self, project: dict, session_id: int):
        """Run a chat in `project`, restoring whatever project was open before."""
        before = self.project
        self.project = project
        self.db.touch_project(project["id"])
        try:
            return self._start_chat(session_id)
        finally:
            if project["name"] == SCRATCH:
                self.project = before

    def chat_panel(self):
        """Chat: [+ New chat] and the old chats (sessions of the scratch workspace)."""
        scratch = self._scratch_project()
        before = self.project
        try:
            while True:
                sessions = self.db.list_sessions(scratch["id"], limit=60)
                if not sessions:
                    self.ui.flash("No chats yet. Start one below.", "info")
                self.ui.begin_screen("chat", ["Home", "Chat"], self._status_lines(), banner=True,
                                     menu=("MENU", HOME_LABELS, 0))
                opts = [("＋ New chat", "start a conversation")] + [self._session_row(s) for s in sessions] \
                    + [("⌕ All conversations", "every project")]
                idx = self.ui.select("Chats", opts, cancel_value=None)
                if idx is None:
                    return None
                if idx == len(opts) - 1:
                    result = self.history_menu()
                elif idx == 0:
                    result = self._open_chat_session(scratch, self._new_session_id(scratch))
                else:
                    result = self._session_actions(sessions[idx - 1])[1]
                self.project = before
                if result in ("quit", "home"):
                    return result
        finally:
            self.project = before

    def projects_panel(self):
        """Projects: [+ New project] and the old projects. Opening one shows its own menu."""
        while True:
            projects = [p for p in self.db.list_projects() if p["name"] != SCRATCH]
            if not projects:
                self.ui.flash("No projects yet. Create one below.", "info")
            self.ui.begin_screen("project", ["Home", "Projects"], self._status_lines(), banner=True,
                                 menu=("MENU", HOME_LABELS, 1))
            opts = [("＋ New project", "create a workspace")] + \
                   [(p["name"], f"{fmt_time(p['last_opened'])} · {short_path(p['path'], 28)}") for p in projects]
            idx = self.ui.select("Projects", opts, cancel_value=None)
            if idx is None:
                return None
            if idx == 0:
                p = self.create_project()
                if not p:
                    continue
            else:
                p = projects[idx - 1]
                if not Path(p["path"]).is_dir():
                    Path(p["path"]).mkdir(parents=True, exist_ok=True)
                self.project = p
                self.db.touch_project(p["id"])
            result = self.project_home()
            if result in ("quit", "home"):
                return result

    def project_home(self):
        """Inside a project: Sessions · Files · Settings · Back, each with its own panel."""
        last = 0
        back = len(PROJECT_MENU) - 1
        panels = [self.sessions_panel, self.files_panel, self.project_manager]
        while True:
            if self.ui.eof or not self.project:
                return None
            self.ui.begin_screen("project", ["Projects", self.project["name"]], self._status_lines(), banner=True)
            idx = self.ui.grid_select(f"PROJECT · {self.project['name']}", PROJECT_MENU, default=last,
                                      cancel_value=back)
            if idx is None or idx == back:
                return None
            last = idx
            result = panels[idx]()
            if result in ("quit", "home"):
                return result

    def _project_screen(self, active: int, crumb: str):
        """Banner + the project menu grid with `active` inverted, for the panels inside a project."""
        self.ui.begin_screen("project", ["Projects", self.project["name"], crumb], self._status_lines(), banner=True,
                             menu=(f"PROJECT · {self.project['name']}", PROJECT_LABELS[:-1], active))

    def sessions_panel(self):
        """Project → Sessions: [+ New session] and the old sessions of this project."""
        while True:
            sessions = self.db.list_sessions(self.project["id"], limit=60)
            if not sessions:
                self.ui.flash("No sessions yet. Start one below.", "info")
            self._project_screen(0, "Sessions")
            opts = [("＋ New session", "start the agent")] + [self._session_row(s) for s in sessions]
            idx = self.ui.select("Sessions", opts, cancel_value=None)
            if idx is None:
                return None
            if idx == 0:
                result = self._open_chat_session(self.project, self._new_session_id(self.project))
            else:
                result = self._session_actions(sessions[idx - 1])[1]
            if result in ("quit", "home"):
                return result

    # ---- files
    def files_panel(self):
        """Project → Files: browse the project tree; open a file to view or edit it."""
        root = Path(self.project["path"]).resolve()
        root.mkdir(parents=True, exist_ok=True)
        cur = root
        while True:
            try:
                entries = sorted((e for e in cur.iterdir() if e.name not in HIDDEN_DIRS),
                                 key=lambda e: (not e.is_dir(), e.name.lower()))
            except OSError as e:
                self.ui.flash(f"Cannot read folder: {e}", "error")
                cur = root
                continue
            rel = "/" if cur == root else "/" + str(cur.relative_to(root)) + "/"
            self._project_screen(1, "Files")
            opts = [("＋ New file", "create and edit")]
            for e in entries:
                if e.is_dir():
                    opts.append((e.name + "/", "folder"))
                else:
                    try:
                        size = f"{e.stat().st_size:,} B"
                    except OSError:
                        size = ""
                    opts.append((e.name, size))
            idx = self.ui.select(f"Files {rel}", opts, cancel_value=None,
                                 back="← Up" if cur != root else "← Back")
            if idx is None:
                if cur == root:
                    return None
                cur = cur.parent
                continue
            if idx == 0:
                name = self.ui.ask("New file name (relative to this folder)")
                target = self._safe_join(root, cur, name) if name else None
                if name and not target:
                    self.ui.error("That path is outside the project.")
                elif target:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.touch(exist_ok=True)
                    self._edit_file(target)
                continue
            entry = entries[idx - 1]
            if entry.is_dir():
                cur = entry.resolve()
            else:
                self._file_actions(entry)

    @staticmethod
    def _safe_join(root: Path, cur: Path, name: str) -> Path | None:
        target = (cur / name).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            return None
        return target

    def _file_actions(self, path: Path):
        idx = self.ui.select(path.name, ["View", "Edit"], cancel_value=None)
        if idx == 0:
            self._view_file(path)
        elif idx == 1:
            self._edit_file(path)

    def _view_file(self, path: Path, max_lines: int = 400):
        from rich.syntax import Syntax
        try:
            data = path.read_bytes()
        except OSError as e:
            self.ui.error(str(e))
            return
        if b"\0" in data[:4096]:
            self.ui.warn("Binary file, not shown.")
            return
        text = data.decode("utf-8", "replace")
        lines = text.splitlines()
        shown = "\n".join(lines[:max_lines])
        self.ui.panel(Syntax(shown, Syntax.guess_lexer(path.name, shown), line_numbers=True, word_wrap=True,
                             theme="monokai"), path.name)
        if len(lines) > max_lines:
            self.ui.info(f"Showing the first {max_lines} of {len(lines)} lines.")
        self.ui.pause()
        self.ui.dirty = False

    def _edit_file(self, path: Path):
        editor = os.environ.get("EDITOR") or next((e for e in ("nano", "micro", "vim", "vi") if shutil.which(e)), None)
        if not editor or not self.ui.interactive:
            self.ui.warn("No editor found. Install one (pkg install nano) or set $EDITOR; the agent can edit files too.")
            return
        try:
            subprocess.run([*editor.split(), str(path)], check=False)
        except OSError as e:
            self.ui.error(f"Could not start {editor}: {e}")
        self.ui.dirty = False

    # ================================================================ chat
    def _prompt_message(self):
        name = self.project["name"] if self.project else "no-project"
        return [("class:hint", f"{name} "), ("class:prompt", "❯ ")]

    def _blocks_fragments(self):
        """The last run's collapsible blocks, drawn in their own window above the input (tap ▶ to open)."""
        from prompt_toolkit.application import get_app
        from prompt_toolkit.mouse_events import MouseEventType
        blocks = self.ui.pending_blocks
        try:
            width = get_app().output.get_size().columns
        except Exception:
            width = self.ui.width

        def click(idx):
            def handler(ev):
                if ev.event_type == MouseEventType.MOUSE_UP:
                    blocks[idx].open = not blocks[idx].open
                    get_app().invalidate()
                    return None
                return NotImplemented
            return handler

        hint = " details · tap ▶ to open, ▼ to close · F6 all" if self.ui.mouse else " details · F6 opens / closes all"
        lines, _ = block_lines(blocks, width, title=hint)
        return blocks_pt(lines, click if self.ui.mouse else None)

    def _turn_fragments(self):
        """The last run's boxes, drawn in their own window above the input (tap a ▶ header to open it)."""
        from prompt_toolkit.application import get_app
        from prompt_toolkit.mouse_events import MouseEventType
        turn = self.ui.pending_turn
        if turn is None:
            return []
        try:
            width = get_app().output.get_size().columns
        except Exception:
            width = self.ui.width

        def click(target):
            def handler(ev):
                if ev.event_type == MouseEventType.MOUSE_UP:
                    turn.toggle(target)
                    get_app().invalidate()
                    return None
                return NotImplemented
            return handler

        lay = layout(turn.boxes[turn.committed:], max(width - 1, 24), time.monotonic(), start=turn.committed,
                     first_title=turn.committed == 0)
        hint = "tap a ▶ to open it, ▼ to close · F6 all" if self.ui.mouse else "F6 opens / closes all"
        return to_pt(lay.lines, click if self.ui.mouse else None) + [("", "\n"), ("class:hint", " " + hint)]

    def _toolbar(self):
        from prompt_toolkit.application import get_app
        from prompt_toolkit.mouse_events import MouseEventType
        try:
            width = get_app().output.get_size().columns
        except Exception:
            width = 80

        def button(label, cmd):
            def handler(ev):
                if ev.event_type == MouseEventType.MOUSE_UP:
                    get_app().exit(result=cmd)
                    return None
                return NotImplemented
            return ("class:toolbar.btn", f" {label} ", handler)

        frags: list = []
        if self.ui.mouse:
            frags += [button("← Back", "/exit"), ("class:toolbar", " "), button("⌂ Home", "/menu"),
                      ("class:toolbar", " "), button("? Help", "/help"), ("class:toolbar", " ")]
        model = self.providers.current_model()
        effort = self.runner.current_effort()
        if width >= 100:
            left = f" {self.providers.current.label} · {model} · effort {effort} "
            keys = " Enter send · // effort · F6 details · F10 home "
        elif width >= 64:
            left = f" {model.split('/')[-1][:22]} · {effort} "
            keys = " Enter send · // effort "
        else:
            left, keys = "", ""
        n = running_count(self.db)
        if n:
            keys += f"· ⚙{n} "
        if not frags and not left:
            left = f" {model.split('/')[-1][:18]} "
        return frags + [("class:toolbar", left), ("class:toolbar.sep", "│" if left and keys else ""),
                        ("class:toolbar", keys)]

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
            return session.prompt(self._prompt_message, bottom_toolbar=self._toolbar)
        except KeyboardInterrupt:
            return ""
        except EOFError:
            return None

    def _freeze_pending(self):
        """A message was accepted: print what sat above the prompt into the scrollback as it was left."""
        turn, self.ui.pending_turn = self.ui.pending_turn, None
        if turn is not None:
            print_static(self.ui.console, turn.boxes[turn.committed:], time.monotonic(), start=turn.committed,
                         first_title=turn.committed == 0)
            turn.committed = len(turn.boxes)
        if self.ui.pending_blocks:
            if self.ui.interactive:               # the prompt erased its window: draw the blocks where they were
                self.ui.print_blocks_collapsed(self.ui.pending_blocks)
            self.ui.last_blocks, self.ui.pending_blocks = self.ui.pending_blocks, []

    def _make_prompt_session(self):
        if not self.ui.interactive:
            return None
        from prompt_toolkit import PromptSession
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

        @kb.add("f6")
        def _(e):
            if self.ui.pending_turn is not None:
                self.ui.pending_turn.toggle_all()
            toggle_all(self.ui.pending_blocks)
            e.app.invalidate()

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
            completer=_make_chat_completer(),
            complete_while_typing=True, key_bindings=kb, style=Style.from_dict(PT_STYLE), multiline=True,
            mouse_support=self.ui.mouse, erase_when_done=True,
            prompt_continuation=lambda width, line_number, is_soft_wrap: [("class:hint", "┆ ".rjust(width))])

        def on_insert(_buf):
            last_insert["t"] = time.monotonic()
        session.default_buffer.on_text_insert += on_insert

        # Blocks get a window of their own above the prompt (a multi-line prompt message loses mouse taps).
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        blocks_win = ConditionalContainer(Window(FormattedTextControl(self._blocks_fragments), dont_extend_height=True),
                                          filter=Condition(lambda: bool(self.ui.pending_blocks)))
        turn_win = ConditionalContainer(Window(FormattedTextControl(self._turn_fragments), dont_extend_height=True),
                                        filter=Condition(lambda: self.ui.pending_turn is not None))
        session.app.layout = Layout(HSplit([turn_win, blocks_win, session.layout.container]),
                                    focused_element=session.default_buffer)
        return session

    def chat_loop(self, session_id: int) -> str:
        self._chat_depth += 1
        try:
            return self._chat_loop(session_id)
        finally:
            self._chat_depth -= 1

    def _chat_loop(self, session_id: int) -> str:
        self.session_id = session_id
        self.runner.effort = None            # every chat starts at the default from Settings
        lines = self._status_lines()
        lines.append(Text("Enter sends · pasted text stays together · / for commands · Ctrl+D leaves", style=DIM))
        name = self.project["name"] if self.project else "no project"
        crumbs = ["Chat", f"#{session_id}"] if name == SCRATCH else ["Projects", name, f"Session #{session_id}"]
        self.ui.begin_screen("chat", crumbs, lines)
        history = self.db.get_messages(session_id)
        if history:
            self.ui.info(f"Resumed — {len(history)} earlier messages. Last ones:")
            self._show_transcript(history[-4:])
        session = self._make_prompt_session()
        self.ui.defer_blocks = session is not None
        try:
            return self._chat_input_loop(session, session_id)
        finally:
            self.ui.defer_blocks = False
            self.ui.pending_blocks = []
            self.ui.pending_turn = None

    def _chat_input_loop(self, session, session_id: int) -> str:
        while True:
            text = self._read_input(session)
            if text is None:
                return "menu"
            text = text.strip()
            if not text:
                continue
            self._freeze_pending()
            if text.startswith("/") and "\n" not in text:
                if session is not None:                    # the prompt erased the line: keep a trace of the command
                    self.ui.console.print(Text("❯ " + text, style=DIM))
                if text.startswith("//"):                  # `//` = effort list, `//high` = set it
                    self.cmd_effort(text[2:].strip())
                    continue
                action = self.handle_command(text)
                if action in ("menu", "home", "quit", "switch"):
                    return action
                continue
            if not self.project:
                self.ui.error("No project is open. Use /project to open or create one.")
                continue
            print_user_box(self.ui.console, text)
            self.runner.run(text, self.project, session_id)

    # ================================================================ slash commands
    def handle_command(self, line: str) -> str | None:
        parts = line.strip().split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        handlers = {
            "/help": self.show_help, "/?": self.show_help,
            "/model": lambda: self.cmd_model(arg), "/provider": lambda: self.cmd_provider(arg),
            "/effort": lambda: self.cmd_effort(arg),
            "/project": lambda: self.cmd_project(arg), "/search": lambda: self.cmd_search(arg),
            "/test": self.cmd_test, "/history": self.history_menu, "/settings": self.settings_menu,
            "/ps": self.cmd_ps, "/start": lambda: self.cmd_start(arg), "/stop": lambda: self.cmd_stop(arg),
            "/logs": lambda: self.cmd_logs(arg),
            "/tasks": self.show_tasks, "/status": self.show_status, "/git": self.cmd_git,
            "/new": self.cmd_new, "/clear": lambda: self.ui.console.clear(),
            "/expand": self.cmd_expand, "/menu": lambda: "home", "/exit": lambda: "menu", "/quit": lambda: "quit",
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

    def cmd_expand(self):
        turn = self.ui.last_turn
        if turn is None and not self.ui.last_blocks:
            self.ui.info("No details from the last run.")
            return
        if turn is not None and turn.boxes:
            print_static(self.ui.console, turn.boxes, time.monotonic(), expand=True)
        if self.ui.last_blocks:
            self.ui.print_blocks(self.ui.last_blocks)
        self.ui.dirty = True

    @staticmethod
    def _help_blocks() -> list[Block]:
        """HELP_MD as collapsible sections (one per `## ` heading)."""
        blocks: list[Block] = []
        for raw in HELP_MD.splitlines():
            if raw.startswith("## "):
                blocks.append(Block(raw[3:].strip(), kind="help"))
            elif blocks and raw.strip():
                blocks[-1].body.append(raw.replace("**", "").replace("`", "").replace("*", ""))
        for b in blocks:
            b.meta = f"{len(b.body)} lines"
        if blocks:
            blocks[0].open = True
        return blocks

    def show_help(self):
        if self.ui.interactive:
            self.ui.blocks_viewer("CodeDroid Help", self._help_blocks())
            return
        self.ui.begin_screen("main", ["Settings", "Help"]) if not self._in_chat() else None
        self.ui.panel(Markdown(HELP_MD), "CodeDroid Help", border=WHITE)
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
        mark = {"done": "✔", "pending": "○", "in_progress": "◐", "blocked": "⛔", "failed": "✘"}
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

    def cmd_effort(self, arg: str = ""):
        """`//` (no argument) opens the list; `//high` / `/effort high` sets it; `default` goes back to Settings."""
        default = normalize_effort(self.settings.get("agent.effort")) or "medium"
        if arg.strip().lower() in ("default", "reset"):
            self.runner.effort = None
            self._notice(f"Effort reset to the default ({default}).")
            return
        if arg:
            level = normalize_effort(arg)
            if not level:
                self.ui.warn(f"Unknown effort '{arg}'. Choose: {', '.join(EFFORT_LEVELS)}.")
                return
        else:
            cur = self.runner.current_effort()
            options = [(f"{'● ' if k == cur else '  '}{k}", v) for k, v in EFFORT_LEVELS.items()]
            idx = self.ui.select("Effort for this chat", options, default=list(EFFORT_LEVELS).index(cur),
                                 cancel_value=None, accent=WHITE)
            if idx is None:
                return
            level = list(EFFORT_LEVELS)[idx]
        self.runner.effort = level
        self._notice(f"Effort set to {level} for this chat" + (" (the default)." if level == default else
                                                                f". New chats start at {default}."))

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
        idx = self.ui.select(title, opts, accent=WHITE)
        return None if idx is None else rows[idx]["name"]

    def processes_menu(self):
        while True:
            lines = self._project_card()
            accent = self.ui.begin_screen("process", [self.project["name"] if self.project else "Project", "Settings", "Processes"], lines)
            opts = [("List", "what is running"), ("Start", "new or saved command"), ("Stop", ""),
                    ("Restart", ""), ("View logs", "latest output")]
            idx = self.ui.select("Servers, bots and other long-running programs", opts, accent=accent,
                                 cancel_value=None, icons=["☰", "▶", "■", "↻", "≣"])
            if idx is None:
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
            self.ui.begin_screen("main", ["Settings", "AI provider"], self._status_lines())
        idx = self.ui.select("Which AI provider?", opts, default=cur)
        if idx is None:
            return
        self.providers.set_provider(names[idx])
        self._notice(f"Provider: {self.providers.current.label}")
        self._warn_missing_key()

    def select_model(self):
        prov = self.providers.current
        if not self._in_chat():
            self.ui.begin_screen("main", ["Settings", "AI model"], self._status_lines())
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
                self.ui.print(Text.assemble((f"{i}. ", f"bold {WHITE}"), (r["snippet"][:220], DIM)))
        return results, ctx

    def web_research(self):
        while True:
            self.ui.begin_screen("main", ["Settings", "Web search"], self._status_lines())
            q = self.ui.ask("Research query (blank to go back)")
            if not q:
                return
            out = self._do_search(q)
            if not out:
                continue
            results, ctx = out
            while True:
                idx = self.ui.select("Next", ["Summarise with AI", "Read a result", "New search"], cancel_value=None)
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
        l1 = Text.assemble(("Project  ", DIM), (p["name"], f"bold {WHITE}"))
        l2 = Text.assemble(("Folder   ", DIM), (short_path(p["path"], 40), WHITE))
        l3 = Text.assemble(("Files    ", DIM), (str(info["files"]), WHITE),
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
        opts = [("Project info", "languages · files · structure"), ("Plan & task progress", ""),
                ("Git status", ""), ("Run tests", ""), ("Background processes", "servers · bots · logs"),
                ("Rename project", ""), ("Remove from list", "files stay on disk"),
                ("Delete project files", "permanent")]
        icons = ["ⓘ", "✓", "⎇", "▶", "⚙", "✎", "−", "✖"]
        while True:
            if not self.project:
                self.ui.flash("Open a project first.", "warn")
                return None
            accent = self.ui.begin_screen("project", [self.project["name"], "Settings"], self._project_card())
            idx = self.ui.select("Manage the current project", opts, accent=accent, cancel_value=None, icons=icons)
            if idx is None:
                return None
            if idx == 0:
                self.project_info()
            elif idx == 1:
                if not self.session_id:
                    latest = self.db.latest_session(self.project["id"])
                    self.session_id = latest["id"] if latest else None
                self.show_tasks()
            elif idx == 2:
                self.cmd_git()
            elif idx == 3:
                self.cmd_test()
            elif idx == 4:
                self.processes_menu()
            elif idx == 5:
                new = slugify(self.ui.ask("New name") or "")
                if new and not self.db.get_project(new):
                    self.db.rename_project(self.project["id"], new)
                    self.project = self.db.get_project(new)
                    self.ui.flash(f"Renamed to {new} (folder unchanged).")
                elif new:
                    self.ui.error("That name is taken.")
            elif idx == 6:
                if self.ui.confirm(f"Remove '{self.project['name']}' from CodeDroid? Files stay on disk.", False):
                    self.db.delete_project(self.project["id"])
                    self.project = None
                    self.session_id = None
                    self.ui.flash("Removed from the list.")
                    return None                                  # nothing left to manage: back to the project list
            elif idx == 7:
                self._delete_project_files()
                if not self.project:
                    return None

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
        """Every saved conversation across projects."""
        while True:
            sessions = self.db.list_sessions(limit=40)
            if not sessions:
                self.ui.info("No conversations yet.")
                return None
            if not self._in_chat():
                self.ui.begin_screen("history", ["Chat", "All conversations"], self._status_lines(), banner=True,
                                     menu=("MENU", HOME_LABELS, 0))
            idx = self.ui.select("Conversations", [self._session_row(s, True) for s in sessions])
            if idx is None:
                return None
            resumed, result = self._session_actions(sessions[idx])
            if resumed:
                return result

    def _session_actions(self, s: dict) -> tuple[bool, str | None]:
        """Resume / view / delete one saved session. Returns (resumed, result of the chat)."""
        while True:
            act = self.ui.select(f"#{s['id']} {s['title'] or 'untitled'}",
                                 ["Resume", "View transcript", "View agent actions", "Delete"],
                                 cancel_value=None)
            if act == 0:
                return True, self._resume_session(s)
            if act == 1:
                self._show_transcript(self.db.get_messages(s["id"]))
                self.ui.pause()
                self.ui.dirty = False
            elif act == 2:
                runs = list(reversed(self.db.list_runs(s["id"], 40)))
                self.ui.table("Agent actions", ["Step", "Tool", "OK", "Output"],
                              [[r["step"], r["name"], "✓" if r["ok"] else "✗", (r["output"] or "")[:60].replace("\n", " ")]
                               for r in runs] or [["-", "-", "-", "no actions recorded"]])
                self.ui.pause()
                self.ui.dirty = False
            elif act == 3 and self.ui.confirm("Delete this conversation?", False):
                self.db.delete_session(s["id"])
                if self.session_id == s["id"]:
                    self.session_id = None
                self.ui.flash("Conversation deleted.")
                return False, None
            else:
                return False, None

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
        c = self.ui.console
        for m in msgs:
            body = m["content"]
            extra = m.get("extra") or {}
            meta = extra.get("meta") or {}
            if meta.get("nudge") or meta.get("tool_result") and m["role"] == "user":
                continue                      # written by the agent loop, not by the person
            if m["role"] == "user" and not body.startswith("Tool `"):
                c.print(Text.assemble(("❯ ", f"bold {WHITE}"), (body[:900] + ("…" if len(body) > 900 else ""), WHITE)))
            elif m["role"] == "assistant":
                calls = len(extra.get("tool_calls") or []) or len(re.findall(r"```tool", body))
                body = strip_tool_blocks(body) or "(tool calls)"
                if calls:
                    body += f"\n[{calls} tool call(s)]"
                c.print(Text("◆ codedroid", style=f"bold {GREY}"))
                c.print(Text("  " + (body[:900] + ("…" if len(body) > 900 else "")).replace("\n", "\n  "), style=GREY))
            else:
                first = body.splitlines()[0] if body else ""
                c.print(Text(f"[·] {first[:110]}", style=DIM))
        self.ui.dirty = True

    # ================================================================ settings
    def _setting_display(self, key: str) -> str:
        v = self.settings.get(key)
        if key == "agent.max_steps":
            return "unlimited" if v in ("0", "", None) else v
        return v

    def _keys_summary(self) -> str:
        return "  ".join(f"{k.split('_')[0].lower()} {'●' if get_key(k) else '○'}" for k in KEY_NAMES)

    def settings_menu(self):
        """Global settings: provider, model, API keys, web search, agent/UI options, reset, help."""
        n = len(SETTING_ROWS)
        while True:
            head = [("AI provider", self.providers.current.label),
                    ("AI model", self.providers.current_model()),
                    ("API keys", self._keys_summary()),
                    ("Web search", f"{self.settings.get('search.fallback')} · tavily "
                                   f"{'●' if get_key('TAVILY_API_KEY') else '○'}")]
            body = [(label, self._setting_display(key)) for key, label, _k, _r in SETTING_ROWS]
            tail = [("Reset settings", "back to defaults"), ("⚠ Hard reset", "erase EVERYTHING"),
                    ("Help", "commands & shortcuts")]
            opts = head + body + tail
            if not self._in_chat():
                self.ui.begin_screen("settings", ["Home", "Settings"], self._status_lines(), banner=True,
                                     menu=("MENU", HOME_LABELS, 2))
            idx = self.ui.select("Settings", opts, cancel_value=None)
            if idx is None:
                return None
            h = len(head)
            if idx == 0:
                self.select_provider()
            elif idx == 1:
                self.select_model()
            elif idx == 2:
                self._api_keys_menu()
            elif idx == 3:
                self.web_search_menu()
            elif idx < h + n:
                self._edit_setting(SETTING_ROWS[idx - h])
            elif idx == h + n:
                if self.ui.confirm("Reset all settings to defaults? (keys, projects and history are kept)", False):
                    for k in cfg.DEFAULT_SETTINGS:
                        self.db._exec("DELETE FROM preferences WHERE key=?", (k,))
                    self.providers.refresh()
                    self.ui.flash("Settings reset.")
            elif idx == h + n + 1:
                if self.hard_reset_flow():
                    return "home"
            else:
                self.show_help()

    def web_search_menu(self):
        """Settings → Web search: run a search, pick the fallback engine, set the Tavily key."""
        fallback = next(r for r in SETTING_ROWS if r[0] == "search.fallback")
        while True:
            opts = [("Search the web now", "results, summaries, read pages"),
                    ("Fallback engine", self.settings.get("search.fallback")),
                    ("Tavily API key", mask(get_key("TAVILY_API_KEY")))]
            idx = self.ui.select("Web search", opts, cancel_value=None)
            if idx is None:
                return None
            if idx == 0:
                self.web_research()
            elif idx == 1:
                self._edit_setting(fallback)
            else:
                self._set_key("TAVILY_API_KEY")

    def _set_key(self, name: str):
        val = self.ui.ask(f"Paste {name} (input hidden, blank = cancel)", secret=True)
        if val:
            try:
                path = cfg.save_key(name, val)
                self.providers.refresh()
                self.ui.flash(f"{name} saved to {short_path(str(path))}")
            except (ValueError, OSError) as e:
                self.ui.error(str(e))

    def _edit_setting(self, row):
        key, label, kind, spec = row
        if kind == "choice":
            cur = spec.index(self.settings.get(key)) if self.settings.get(key) in spec else 0
            i = self.ui.select(label, spec, default=cur, accent=WHITE)
            if i is not None:
                self.settings.set(key, spec[i])
                self.ui.mouse = self.settings.is_on("ui.touch")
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
            opts = [(k, mask(get_key(k))) for k in KEY_NAMES]
            accent = self.ui.begin_screen("settings", ["Settings", "API keys"],
                                          [Text(f"Saved to {short_path(str(DATA_DIR / '.env'))} and kept across restarts.", style=DIM)])
            idx = self.ui.select("Choose a key to set or replace", opts, accent=accent, cancel_value=None)
            if idx is None:
                return
            self._set_key(KEY_NAMES[idx])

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
