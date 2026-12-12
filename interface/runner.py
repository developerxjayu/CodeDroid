"""Bridges the agent loop and the terminal UI: renders events quietly, wires approvals."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

from rich.padding import Padding
from rich.live import Live
from rich.text import Text

from config.settings import BACKUP_DIR, DATA_DIR, DEFAULT_EFFORT, normalize_effort
from core.executor import strip_tool_blocks
from core.orchestrator import Agent, AgentConfig, RunResult
from providers.base import ProviderError
from tools.base import ToolContext, default_registry

from .animations import StreamView
from .blocks import Block, count_meta
from .theme import DIM, EDGE, GREEN, GREY, RED, WHITE, YELLOW
from .ui import UI

MAX_LIVE_LINES = 30
# Results of these tools are shown as one dim line; everything else (commands, tests, logs) gets a panel.
QUIET_TOOLS = {"write_file", "append_file", "edit_file", "make_dir", "move_path", "delete_path", "read_file",
               "list_dir", "search_files", "project_info", "check_toolchain", "git_init", "git_branch", "git_commit",
               "web_search", "web_fetch", "git_status", "git_log", "git_diff", "stop_process", "restart_process"}


def brief(name: str, args: dict, limit: int = 70) -> str:
    """Short human description of a tool call's target."""
    for key in ("path", "command", "name", "query", "url", "src", "message"):
        if key in args and args[key]:
            v = str(args[key]).replace("\n", " ")
            if key == "command":
                v = "$ " + v
            if name == "write_file" and "content" in args:
                v += f"  ({len(str(args['content']).splitlines())} lines)"
            return v if len(v) <= limit else v[: limit - 1] + "…"
    if args:
        v = json.dumps(args)[:limit]
        return v
    return ""


class AgentRunner:
    """Runs the agent for one user request and renders what it does."""

    def __init__(self, ui: UI, db, settings, providers, registry=None):
        self.ui = ui
        self.db = db
        self.settings = settings
        self.providers = providers
        self.registry = registry or default_registry()
        self.session_auto_edits = False
        self.effort: str | None = None          # per-chat override from `//`; None = Settings default
        self._stream: StreamView | None = None
        self._live_lines = 0
        self._last_prose = ""
        self._pending: dict | None = None
        self._live: Live | None = None
        self._tail: list[str] = []

    # ---- approvals ---------------------------------------------------------
    def _approve(self, kind: str, summary: str, detail: str) -> bool:
        self._close_stream()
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
        """Command output streams into a small transient tail; the full text ends up in a collapsible block."""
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

    # ---- event rendering ---------------------------------------------------
    def _close_stream(self):
        self._end_live()
        if self._stream:
            self._stream.__exit__(None, None, None)
            self._stream = None

    def _open_stream(self):
        self._close_stream()
        self._stream = StreamView(self.ui.console, enabled=self.settings.is_on("ui.stream"),
                                  show_reasoning=self.settings.is_on("ui.show_reasoning"))
        self._stream.__enter__()

    def on_event(self, kind: str, p: dict):
        c = self.ui.console
        if kind == "status":
            c.print(Text(f"[◈] {p['text']}", style=f"bold {GREY}"))
        elif kind == "plan":
            if len(p["tasks"]) >= 2:
                self._block("Plan", [f"{i}. {t}" for i, t in enumerate(p["tasks"], 1)],
                            count_meta(len(p["tasks"]), "step"), kind="plan")
        elif kind == "step":
            self._open_stream()
        elif kind == "retry":
            err = " ".join(str(p.get("error", "")).split())
            err = err if len(err) <= 120 else err[:119] + "…"
            c.print(Text(f"[!] {err} — retry {p['attempt']}/{p['max']} in {p['delay']:.0f}s", style=f"bold {YELLOW}"))
            self._open_stream()     # fresh view: whatever the failed attempt streamed is discarded
        elif kind == "token":
            if self._stream:
                self._stream.feed(p["text"])
        elif kind == "reasoning":
            if self._stream:
                self._stream.feed_reasoning(p["text"])
        elif kind == "assistant_done":
            self._close_stream()
            self._show_reasoning(p.get("reasoning", ""))
            prose = strip_tool_blocks(p["text"])
            self._last_prose = prose
            if prose:
                self._say(prose)
        elif kind == "tool_call":
            self._live_lines = 0
            self._pending = p
        elif kind == "tool_result":
            self._render_result(p)
        elif kind == "warning":
            self._close_stream()
            c.print(Text(f"[!] {p['text']}", style=f"bold {YELLOW}"))
        elif kind == "error":
            self._close_stream()
            self.ui.error(p["text"])

    def _say(self, prose: str):
        """Assistant text, terminal style: a marker line, then plain markdown (no bubble)."""
        self.ui.console.print(Text("◆ codedroid", style=f"bold {GREY}"))
        self.ui.console.print(Padding(self._md(prose), (0, 0, 0, 2)))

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

    def _show_reasoning(self, reasoning: str):
        if not reasoning or not self.settings.is_on("ui.show_reasoning"):
            return
        lines = [l for l in reasoning.splitlines() if l.strip()]
        if lines:
            self._block("Thinking", lines, count_meta(len(lines)), kind="thinking")

    @staticmethod
    def _md(text: str):
        from rich.markdown import Markdown
        return Markdown(text, code_theme="monokai") if len(text) < 3000 else Text(text)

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
                           stream=self.settings.is_on("ui.stream"))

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
        agent = Agent(db=self.db, provider=provider, model=model, registry=self.registry,
                      ctx=self.make_ctx(project), session_id=session_id, project_id=project["id"],
                      config=self.build_config(), on_event=self.on_event)
        self._last_prose = ""
        try:
            result = agent.run(request)
        except KeyboardInterrupt:
            self._close_stream()
            self.ui.console.print(Text("[!] cancelled", style=f"bold {YELLOW}"))
            return RunResult("cancelled", "Cancelled by user.")
        finally:
            self._close_stream()
        self._report(result)
        return result

    def _report(self, r: RunResult):
        c = self.ui.console
        self._flush_call("·")
        stats = f"{r.steps} step{'s' if r.steps != 1 else ''} · {r.tool_calls} tool call{'s' if r.tool_calls != 1 else ''}"
        if r.failures:
            stats += f" · {r.failures} failed"
        if r.tasks_total > 1:
            stats += f" · {r.tasks_done}/{r.tasks_total} tasks"
        if r.status == "finished":
            if r.chat:                                   # small talk / plain question: just the reply
                if not r.shown and r.summary:
                    self._say(r.summary)
                c.print()
                return
            if r.shown:                                  # the final answer is already on screen
                c.print(Text(f"[✓] done · {stats}", style=f"bold {GREEN}"))
            else:
                self._say(r.summary)
                c.print(Text(f"[✓] done · {stats}", style=f"bold {GREEN}"))
            c.print()
            return
        color, label = {"max_steps": (YELLOW, "paused"), "aborted": (RED, "stopped"), "error": (RED, "failed"),
                        "cancelled": (YELLOW, "cancelled")}.get(r.status, (WHITE, r.status))
        c.print(Text(f"[{'!' if color == YELLOW else '✗'}] {label} · {stats}", style=f"bold {color}"))
        c.print(Padding(Text(r.summary, style=GREY), (0, 0, 0, 2)))
        c.print()
