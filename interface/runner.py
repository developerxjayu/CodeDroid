"""Bridges the agent loop and the terminal UI: renders events, wires approvals."""
from __future__ import annotations

import json
from pathlib import Path

from rich.panel import Panel
from rich.text import Text

from config.settings import BACKUP_DIR
from core.orchestrator import Agent, AgentConfig, RunResult
from providers.base import ProviderError
from tools.base import ToolContext, default_registry

from .animations import StreamView
from .theme import BLUE, CYAN, DIM, GREEN, MAGENTA, RED
from .ui import UI, strip_tool_blocks

MAX_LIVE_LINES = 40


def short_args(args: dict, limit: int = 90) -> str:
    parts = []
    for k, v in args.items():
        s = v if isinstance(v, str) else json.dumps(v)
        s = s.replace("\n", "⏎")
        parts.append(f"{k}={s[:40] + '…' if len(s) > 40 else s}")
    out = ", ".join(parts)
    return out if len(out) <= limit else out[: limit - 1] + "…"


class AgentRunner:
    """Runs the agent for one user request and renders everything it does."""

    def __init__(self, ui: UI, db, settings, providers, registry=None):
        self.ui = ui
        self.db = db
        self.settings = settings
        self.providers = providers
        self.registry = registry or default_registry()
        self.session_auto_edits = False
        self._stream: StreamView | None = None
        self._live_lines = 0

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
            search_fallback=self.settings.get("search.fallback"), on_output=self._on_cmd_output)

    def _on_cmd_output(self, line: str):
        self._live_lines += 1
        if self._live_lines <= MAX_LIVE_LINES:
            self.ui.console.print(Text("   │ " + line.rstrip("\n")[:200], style=DIM), highlight=False)
        elif self._live_lines == MAX_LIVE_LINES + 1:
            self.ui.console.print(Text("   │ … (output continues, full text goes to the agent)", style=DIM))

    # ---- event rendering ---------------------------------------------------
    def _close_stream(self):
        if self._stream:
            self._stream.__exit__(None, None, None)
            self._stream = None

    def on_event(self, kind: str, p: dict):
        c = self.ui.console
        if kind == "status":
            c.print(Text(f"◈ {p['text']}", style=f"bold {MAGENTA}"))
        elif kind == "plan":
            body = Text()
            for i, t in enumerate(p["tasks"], 1):
                body.append(f"○ {i}. ", style=f"bold {MAGENTA}")
                body.append(t + "\n")
            c.print(Panel(body, title=Text(" Plan ", style=f"bold {CYAN}"), title_align="left",
                          border_style=BLUE, padding=(0, 1)))
        elif kind == "step":
            self._close_stream()
            c.print(Text(f"── step {p['n']}/{p['max']} ──", style=DIM))
            self._stream = StreamView(c, "thinking", enabled=self.settings.is_on("ui.stream"))
            self._stream.__enter__()
        elif kind == "token":
            if self._stream:
                self._stream.feed(p["text"])
        elif kind == "assistant_done":
            self._close_stream()
            prose = strip_tool_blocks(p["text"])
            if prose:
                self.ui.panel(Text(prose) if len(prose) > 3000 else self._md(prose), "CodeDroid", border=CYAN)
        elif kind == "tool_call":
            self._live_lines = 0
            c.print(Text.assemble(("⚙ ", f"bold {MAGENTA}"), (p["name"], f"bold {CYAN}"),
                                  (f"  {short_args(p['args'])}", DIM)))
        elif kind == "tool_result":
            self._render_result(p)
        elif kind == "task":
            c.print(Text(f"✔ subtask {p['index']} {p['status']}", style=f"bold {GREEN}"))
        elif kind == "warning":
            self._close_stream()
            self.ui.warn(p["text"])
        elif kind == "error":
            self._close_stream()
            self.ui.error(p["text"])

    @staticmethod
    def _md(text: str):
        from rich.markdown import Markdown
        return Markdown(text, code_theme="monokai")

    def _render_result(self, p: dict):
        lines = p["output"].splitlines()
        shown = lines[:14]
        if len(lines) > 14:
            shown.append(f"… (+{len(lines) - 14} more lines, full output sent to the agent)")
        color = GREEN if p["ok"] else RED
        self.ui.console.print(Panel(Text("\n".join(shown), style="#c7d3ee"), border_style=color, padding=(0, 1),
                                    title=Text(f" {'✔' if p['ok'] else '✘'} {p['name']} ", style=f"bold {color}"),
                                    title_align="left"))

    # ---- run ---------------------------------------------------------------
    def run(self, request: str, project: dict, session_id: int) -> RunResult | None:
        try:
            provider = self.providers.current
            model = self.providers.current_model()
        except ProviderError as e:
            self.ui.error(str(e))
            return None
        if not provider.configured:
            self.ui.error(f"{provider.key_env} is not set.\nAdd it to your environment or a .env file "
                          f"(or use Settings → API keys), then try again.")
            return None
        cfg = AgentConfig(max_steps=self.settings.get_int("agent.max_steps", 25),
                          max_retries=self.settings.get_int("agent.max_retries", 3),
                          planning=self.settings.is_on("agent.planning"),
                          stream=self.settings.is_on("ui.stream"))
        agent = Agent(db=self.db, provider=provider, model=model, registry=self.registry,
                      ctx=self.make_ctx(project), session_id=session_id, project_id=project["id"],
                      config=cfg, on_event=self.on_event)
        self.ui.console.print(Text(f"▶ {provider.label} · {model}", style=f"bold {BLUE}"))
        try:
            result = agent.run(request)
        except KeyboardInterrupt:
            self._close_stream()
            self.ui.warn("Cancelled.")
            return RunResult("cancelled", "Cancelled by user.")
        finally:
            self._close_stream()
        self._report(result)
        return result

    def _report(self, r: RunResult):
        style = {"finished": GREEN, "max_steps": "#ffd23f", "aborted": RED, "error": RED, "cancelled": "#ffd23f"}
        color = style.get(r.status, CYAN)
        body = Text()
        body.append(f"{r.summary}\n\n", style="bold" if r.status == "finished" else "")
        body.append(f"status: {r.status} · steps: {r.steps} · tool calls: {r.tool_calls} · failures: {r.failures}",
                    style=DIM)
        self.ui.console.print(Panel(body, title=Text(" Report ", style=f"bold {color}"), title_align="left",
                                    border_style=color, padding=(0, 1)))
