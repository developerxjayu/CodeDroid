"""Bridges the agent loop and the terminal UI: renders events quietly, wires approvals."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

from rich.panel import Panel
from rich.text import Text

from config.settings import BACKUP_DIR, DATA_DIR
from core.executor import strip_tool_blocks
from core.orchestrator import Agent, AgentConfig, RunResult
from providers.base import ProviderError
from tools.base import ToolContext, default_registry

from .animations import StreamView
from .theme import BLUE, CYAN, DIM, GREEN, MAGENTA, RED, YELLOW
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
        self._stream: StreamView | None = None
        self._live_lines = 0
        self._last_prose = ""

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
        self._live_lines += 1
        if self._live_lines <= MAX_LIVE_LINES:
            self.ui.console.print(Text("   │ " + line.rstrip("\n")[:160], style=DIM), highlight=False)
        elif self._live_lines == MAX_LIVE_LINES + 1:
            self.ui.console.print(Text("   │ …", style=DIM))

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
            if len(p["tasks"]) >= 2:
                body = Text()
                for i, t in enumerate(p["tasks"], 1):
                    body.append(f"{i}. ", style=f"bold {MAGENTA}")
                    body.append(t + ("\n" if i < len(p["tasks"]) else ""))
                c.print(Panel(body, title=Text(" Plan ", style=f"bold {CYAN}"), title_align="left",
                              border_style=BLUE, padding=(0, 1)))
        elif kind == "step":
            self._close_stream()
            self._stream = StreamView(c, enabled=self.settings.is_on("ui.stream"),
                                      show_reasoning=self.settings.is_on("ui.show_reasoning"))
            self._stream.__enter__()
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
                self.ui.console.print(Panel(self._md(prose), title=Text(" CodeDroid ", style=f"bold {CYAN}"),
                                            title_align="left", border_style=CYAN, padding=(0, 1)))
        elif kind == "tool_call":
            self._live_lines = 0
            c.print(Text.assemble(("⚙ ", f"bold {MAGENTA}"), (p["name"], f"bold {CYAN}"),
                                  ("  " + brief(p["name"], p["args"]), DIM)))
        elif kind == "tool_result":
            self._render_result(p)
        elif kind == "warning":
            self._close_stream()
            c.print(Text(f"⚠ {p['text']}", style=f"bold {YELLOW}"))
        elif kind == "error":
            self._close_stream()
            self.ui.error(p["text"])

    def _show_reasoning(self, reasoning: str):
        if not reasoning or not self.settings.is_on("ui.show_reasoning"):
            return
        width = max(self.ui.console.size.width - 6, 24)
        lines: list[str] = []
        for raw in reasoning.splitlines():
            lines.extend(textwrap.wrap(raw, width) or [""])
        lines = [l for l in lines if l.strip()]
        hidden = max(0, len(lines) - 14)
        shown = lines[-14:]
        body = Text("\n".join(shown), style=f"italic {DIM}")
        title = f" Reasoning{f' (+{hidden} earlier lines)' if hidden else ''} "
        self.ui.console.print(Panel(body, title=Text(title, style=DIM), title_align="left",
                                    border_style="#2c3a5c", padding=(0, 1)))

    @staticmethod
    def _md(text: str):
        from rich.markdown import Markdown
        return Markdown(text, code_theme="monokai") if len(text) < 3000 else Text(text)

    def _render_result(self, p: dict):
        c = self.ui.console
        lines = p["output"].splitlines()
        if p["ok"] and p["name"] in QUIET_TOOLS:
            first = next((l for l in lines if l.strip()), "ok")
            c.print(Text(f"  ✔ {first[:110]}" + ("…" if len(first) > 110 else ""), style=DIM))
            return
        if self._live_lines and p["ok"] and p["name"] == "run_command" and self._live_lines <= MAX_LIVE_LINES:
            c.print(Text(f"  ✔ {p['name']} finished" + (f" · {lines[-1].strip()[:60]}" if lines and lines[-1].startswith("[exit") else ""),
                         style=DIM))
            return
        shown = lines[:12] if p["ok"] else lines[-12:]
        if self._live_lines and not p["ok"]:
            shown = lines[-4:]
        if len(lines) > 12 and not (self._live_lines and not p["ok"]):
            shown.append(f"… ({len(lines) - 12} more lines sent to the agent)") if p["ok"] else shown.insert(
                0, f"… ({len(lines) - 12} earlier lines sent to the agent)")
        color = GREEN if p["ok"] else RED
        c.print(Panel(Text("\n".join(shown), style="#c7d3ee"), border_style=color, padding=(0, 1),
                      title=Text(f" {'✔' if p['ok'] else '✘'} {p['name']} ", style=f"bold {color}"),
                      title_align="left"))

    # ---- run ---------------------------------------------------------------
    def build_config(self) -> AgentConfig:
        return AgentConfig(max_steps=self.settings.get_int("agent.max_steps", 0),
                           max_retries=self.settings.get_int("agent.max_retries", 3),
                           max_tokens=self.settings.get_int("agent.max_tokens", 8192),
                           planning=self.settings.is_on("agent.planning"),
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
            self.ui.console.print(Text("■ Cancelled.", style=f"bold {YELLOW}"))
            return RunResult("cancelled", "Cancelled by user.")
        finally:
            self._close_stream()
        self._report(result)
        return result

    def _report(self, r: RunResult):
        c = self.ui.console
        stats = f"{r.steps} step{'s' if r.steps != 1 else ''} · {r.tool_calls} tool call{'s' if r.tool_calls != 1 else ''}"
        if r.failures:
            stats += f" · {r.failures} failed"
        if r.tasks_total > 1:
            stats += f" · {r.tasks_done}/{r.tasks_total} tasks"
        if r.status == "finished":
            if r.chat:                                   # small talk / plain question: just the reply
                if not r.shown and r.summary:
                    c.print(Panel(self._md(r.summary), title=Text(" CodeDroid ", style=f"bold {CYAN}"),
                                  title_align="left", border_style=CYAN, padding=(0, 1)))
                c.print()
                return
            if r.shown:                                  # the final answer is already on screen
                c.print(Text(f"✔ Done · {stats}", style=f"bold {GREEN}"))
            else:
                c.print(Panel(Text(r.summary), title=Text(" ✔ Done ", style=f"bold {GREEN}"), title_align="left",
                              subtitle=Text(f" {stats} ", style=DIM), border_style=GREEN, padding=(0, 1)))
            c.print()
            return
        color, label = {"max_steps": (YELLOW, "Paused"), "aborted": (RED, "Stopped"), "error": (RED, "Failed"),
                        "cancelled": (YELLOW, "Cancelled")}.get(r.status, (CYAN, r.status))
        c.print(Panel(Text(r.summary), title=Text(f" {label} ", style=f"bold {color}"), title_align="left",
                      subtitle=Text(f" {stats} ", style=DIM), border_style=color, padding=(0, 1)))
        c.print()
