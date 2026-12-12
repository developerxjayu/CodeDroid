"""Bridges the agent loop and the terminal UI: renders events quietly, wires approvals."""
from __future__ import annotations

import json
import textwrap
import time
import threading
from pathlib import Path

from rich.live import Live
from rich.text import Text

from config.settings import BACKUP_DIR, DATA_DIR, DEFAULT_EFFORT, normalize_effort
from core.executor import strip_tool_blocks
from core.orchestrator import Agent, AgentConfig, RunResult
from providers.base import ProviderError
from tools.base import ToolContext, default_registry

from .blocks import Block, count_meta
from .live import LiveRun
from .theme import DIM, EDGE, GREEN, GREY, RED, WHITE, YELLOW
from .turn import Turn, brief, print_static
from .ui import UI

MAX_LIVE_LINES = 30
# Results of these tools are shown as one dim line; everything else (commands, tests, logs) gets a panel.
QUIET_TOOLS = {"write_file", "append_file", "edit_file", "make_dir", "move_path", "delete_path", "read_file",
               "list_dir", "search_files", "project_info", "check_toolchain", "git_init", "git_branch", "git_commit",
               "web_search", "web_fetch", "git_status", "git_log", "git_diff", "stop_process", "restart_process"}


class AgentRunner:
    """Runs the agent for one user request and renders what it does.

    In a terminal the agent runs in a worker thread while `LiveRun` draws the turn's boxes (tap to open);
    without a terminal (pipes, tests) it runs inline and each finished box is printed as it completes.
    """

    def __init__(self, ui: UI, db, settings, providers, registry=None):
        self.ui = ui
        self.db = db
        self.settings = settings
        self.providers = providers
        self.registry = registry or default_registry()
        self.session_auto_edits = False
        self.effort: str | None = None          # per-chat override from `//`; None = Settings default
        self._run: LiveRun | None = None        # the live view of the run in progress, if any
        self._live_lines = 0
        self._pending: dict | None = None
        self._live = None                       # transient Rich tail for commands run outside a live run
        self._tail: list[str] = []

    # ---- approvals ---------------------------------------------------------
    def _approve(self, kind: str, summary: str, detail: str) -> bool:
        run = self._run
        if run is not None and threading.current_thread() is not threading.main_thread():
            # the agent runs in a worker thread: the dialog must be shown by the main thread
            return run.ask(lambda: self._approve_now(kind, summary, detail))
        return self._approve_now(kind, summary, detail)

    def _approve_now(self, kind: str, summary: str, detail: str) -> bool:
        choice = self.ui.approve(kind, summary, detail, allow_session=(kind == "edit"))
        if choice == "session":
            self.session_auto_edits = True
            self.ui.ok("File edits will be auto-approved for this session (commands & deletions still ask).")
            return True
        return choice == "yes"

    def make_ctx(self, project: dict) -> ToolContext:
        root = Path(project["path"])
        root.mkdir(parents=True, exist_ok=True)
        auto = "edits" if self.session_auto_edits else self.settings.get("agent.auto_approve")
        if auto not in ("off", "edits", "all"):
            auto = "off"
        return ToolContext(
            root=root, approve=self._approve, backup_dir=BACKUP_DIR / project["name"], settings=self.settings,
            command_timeout=self.settings.get_int("agent.command_timeout", 120), auto_approve=auto,
            search_fallback=self.settings.get("search.fallback"), on_output=self._on_cmd_output,
            project_id=project["id"], log_dir=DATA_DIR / "logs" / project["name"])

    def _on_cmd_output(self, line: str):
        """Command output: into the running tool's box during a run, else a small transient tail."""
        if self._run is not None:
            self._run.on_output(line)
            return
        self._live_lines += 1
        self._tail = (self._tail + [line.rstrip("\n")[:160]])[-5:]
        c = self.ui.console
        if not c.is_terminal:
            return
        if self._live is None:
            self._live = Live(console=c, refresh_per_second=8, transient=True)
            self._live.start()
        self._live.update(Text("\n".join("   │ " + l for l in self._tail), style=DIM))

    def _end_live(self):
        if self._live:
            self._live.stop()
            self._live = None
        self._tail = []

    def _flush_call(self, mark: str, style: str = DIM, note: str = ""):
        """Print the pending tool call as one line: [mark] name  target  — note."""
        p, self._pending = self._pending, None
        if p:
            line = Text.assemble((f"[{mark}] ", style), (p["name"], f"bold {WHITE}"),
                                 ("  " + brief(p["name"], p["args"]), DIM))
            if note:
                line.append("  — " + note, style=DIM)
            self.ui.console.print(line)

    def _block(self, title: str, body: list[str], meta: str = "", mark: str = "", kind: str = "info"):
        """Hand a collapsible block to the UI (shown above the next prompt, or printed when there is none)."""
        self.ui.add_block(Block(title, body, meta, mark, kind,
                                open=self.settings.get("ui.blocks") == "expanded"))

    def _render_result(self, p: dict):
        """Quiet tools collapse to one `[✓] tool target` line; bulky output becomes a collapsible block."""
        self._end_live()
        c = self.ui.console
        lines = p["output"].splitlines()
        first = next((l for l in lines if l.strip()), "ok" if p["ok"] else "failed")
        note = first[:80] + ("…" if len(first) > 80 else "")
        if p["name"] in QUIET_TOOLS:
            if self._pending:
                self._flush_call("✓" if p["ok"] else "✗", GREEN if p["ok"] else RED, note)
            else:
                c.print(Text(f"  [{'✓' if p['ok'] else '✗'}] {note}", style=DIM))
            if p["ok"]:
                return
            self._block(p["name"], lines, count_meta(len(lines)), "fail", "command")
            return
        call, self._pending = self._pending, None
        title = p["name"] + (("  " + brief(p["name"], call["args"])) if call else "")
        tail = lines[-1].strip() if lines and lines[-1].startswith("[exit") else ""
        meta = (tail.strip("[]") + " · " if tail else "") + count_meta(len(lines))
        if not p["ok"]:
            c.print(Text.assemble(("[✗] ", f"bold {RED}"), (title, WHITE)))
        self._block(title, lines or ["(no output)"], meta, "ok" if p["ok"] else "fail", "command")

    # ---- run ---------------------------------------------------------------
    def current_effort(self) -> str:
        """This chat's effort (set with `//`), else the default from Settings."""
        return (normalize_effort(self.effort) or normalize_effort(self.settings.get("agent.effort"))
                or DEFAULT_EFFORT)

    def build_config(self) -> AgentConfig:
        effort = self.current_effort()
        return AgentConfig(effort=effort, max_steps=self.settings.get_int("agent.max_steps", 0),
                           max_retries=self.settings.get_int("agent.max_retries", 3),
                           max_tokens=self.settings.get_int("agent.max_tokens", 8192),
                           # low effort skips the separate planning call (one task, no extra round trip)
                           planning=self.settings.is_on("agent.planning") and effort != "low",
                           stream=self.settings.is_on("ui.stream"),
                           tool_mode=self.settings.get("agent.tool_mode"),
                           context_tokens=self.settings.get_int("agent.context_tokens", 0),
                           max_minutes=self.settings.get_int("agent.max_minutes", 0))

    def run(self, request: str, project: dict, session_id: int) -> RunResult | None:
        try:
            provider = self.providers.current
            model = self.providers.current_model()
        except ProviderError as e:
            self.ui.error(str(e))
            return None
        if not provider.configured:
            self.ui.error(f"{provider.key_env} is not set.\nAdd it in Settings → API keys (or your .env), then try again.")
            return None
        turn = Turn(request)
        agent = Agent(db=self.db, provider=provider, model=model, registry=self.registry,
                      ctx=self.make_ctx(project), session_id=session_id, project_id=project["id"],
                      config=self.build_config())
        self.ui.last_turn = turn
        if self.ui.interactive and self.ui.console.is_terminal:
            return self._run_live(agent, turn, request)
        return self._run_inline(agent, turn, request)

    @staticmethod
    def _execute(agent: Agent, request: str) -> RunResult:
        try:
            return agent.run(request)
        except KeyboardInterrupt:
            return RunResult("cancelled", "Cancelled by user.")

    def _run_live(self, agent: Agent, turn: Turn, request: str) -> RunResult:
        live = LiveRun(self.ui, turn)
        agent.emit = live.on_event
        live.cancel_cb = agent.cancel.set

        def work() -> RunResult:
            result = self._execute(agent, request)
            with live.lock:
                turn.finish(result.status, result.summary, result.shown)
            return result

        self._run = live
        try:
            result = live.run(work)
        except BaseException:
            agent.cancel.set()
            raise
        finally:
            self._run = None
        if result is None:                                  # the user stopped waiting for the worker
            agent.cancel.set()
            result = RunResult("cancelled", "Cancelled by user.")
        self._leave_turn(turn)
        return result

    def _leave_turn(self, turn: Turn) -> None:
        """Keep the unprinted boxes tappable above the next prompt, or print them when there is no prompt."""
        if self.ui.defer_blocks:
            self.ui.pending_turn = turn
        else:
            print_static(self.ui.console, turn.boxes[turn.committed:], time.monotonic(), start=turn.committed,
                         first_title=turn.committed == 0, expand=True)
            turn.committed = len(turn.boxes)
        self.ui.dirty = True

    def _run_inline(self, agent: Agent, turn: Turn, request: str) -> RunResult:
        """No terminal to draw on: run here and print each box (fully expanded) as soon as it is finished."""
        def emit(kind: str, payload: dict) -> None:
            turn.apply(kind, payload)
            self._print_closed(turn)

        agent.emit = emit
        result = self._execute(agent, request)
        turn.finish(result.status, result.summary, result.shown)
        self._print_closed(turn)
        self.ui.dirty = True
        return result

    def _print_closed(self, turn: Turn) -> None:
        while turn.committed < len(turn.boxes) and turn.boxes[turn.committed].closed:
            i = turn.committed
            print_static(self.ui.console, [turn.boxes[i]], time.monotonic(), start=i, first_title=(i == 0),
                         expand=True)
            turn.committed += 1
