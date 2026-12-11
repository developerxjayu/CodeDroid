"""Boot sequence, spinners and progress helpers."""
from __future__ import annotations

import re
import textwrap
import time
from contextlib import contextmanager

from rich.align import Align
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.spinner import Spinner
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.text import Text

from core.executor import split_think

from .theme import BLUE, CYAN, DIM, EDGE, GREY, MAGENTA, WHITE, banner_art, banner_text, gradient

GLITCH = "▒░▓█▌▐╳#%&@"


def boot_sequence(console: Console, steps: list[tuple[str, callable]], version: str, tagline: str,
                  animate: bool = True) -> None:
    """Glitch-reveal the banner, then run init steps under a progress bar."""
    art, shades = banner_art(min(console.size.width, 140), console.size.height)
    if animate and console.is_terminal:
        import random
        rnd = random.Random(7)
        with Live(console=console, refresh_per_second=24, transient=True) as live:
            for frame in range(7):
                lines = Text()
                for line, shade in zip(art, shades):
                    shown = "".join(
                        ch if (ch == " " or rnd.random() < (frame + 1) / 7) else rnd.choice(GLITCH) for ch in line)
                    lines.append(shown + "\n", style=f"bold {shade}")
                live.update(Align.center(lines))
                time.sleep(0.07)
    console.print(Align.center(banner_text(console.size.width, console.size.height)), end="")
    console.print(Align.center(gradient(f"v{version} · {tagline}")))
    console.print()

    progress = Progress(SpinnerColumn(style=MAGENTA), TextColumn("[cd.cyan]{task.description}"),
                        BarColumn(bar_width=18, complete_style=WHITE, finished_style=GREY, style="#2a2a2a"),
                        TimeElapsedColumn(), console=console, transient=False)
    with progress:
        task = progress.add_task("", total=len(steps))
        for label, fn in steps:
            progress.update(task, description=label)
            try:
                fn()
            except Exception as e:  # boot steps must not kill the app
                console.print(f"[cd.warn]! {label}: {e}[/]")
            if animate and console.is_terminal:
                time.sleep(0.12)
            progress.advance(task)
        progress.update(task, description="Systems online")


@contextmanager
def thinking(console: Console, label: str = "Thinking", animate: bool = True):
    """Spinner context. Yields an update(text) function."""
    if not (animate and console.is_terminal):
        yield lambda text: None
        return
    status = console.status(Text(label, style=f"bold {CYAN}"), spinner="dots12", spinner_style=MAGENTA)
    status.start()
    try:
        yield lambda text: status.update(Text(text, style=f"bold {CYAN}"))
    finally:
        status.stop()


class StreamView:
    """Live view while the model works.

    Shows a spinner, the model's reasoning (last few lines, dim italic) and a one-line status such as
    "preparing write_file → styles.css". Raw tool JSON is never displayed.
    """

    def __init__(self, console: Console, enabled: bool = True, show_reasoning: bool = True):
        self.console = console
        self.enabled = enabled and console.is_terminal
        self.show_reasoning = show_reasoning
        self.buf = ""
        self.reasoning = ""
        self.live: Live | None = None
        self._last = 0.0
        self._t0 = time.time()

    def __enter__(self):
        if self.enabled:
            self.live = Live(self._render(), console=self.console, refresh_per_second=10, transient=True)
            self.live.start()
        return self

    def feed(self, text: str) -> None:
        self.buf += text
        self._tick()

    def feed_reasoning(self, text: str) -> None:
        self.reasoning += text
        self._tick()

    def _tick(self) -> None:
        if self.live and time.time() - self._last > 0.1:
            self._last = time.time()
            self.live.update(self._render())

    @staticmethod
    def status_for(content: str) -> str:
        if "```tool" in content or "```json tool" in content:
            tools = re.findall(r'"(?:tool|name)"\s*:\s*"([A-Za-z_]+)"', content)
            paths = re.findall(r'"(?:path|name|command)"\s*:\s*"([^"]{1,60})', content)
            tool = tools[-1] if tools else "a tool call"
            target = f" → {paths[-1]}" if paths else ""
            return f"preparing {tool}{target}  ({len(content) / 1000:.1f}k chars)"
        prose = [l for l in content.splitlines() if l.strip()]
        return prose[-1].strip() if prose else "working…"

    def _render(self):
        think, content = split_think(self.buf)
        reasoning = (self.reasoning + ("\n" + think if think else "")).strip()
        width = max(self.console.size.width - 8, 20)
        status = self.status_for(content)
        status = status if len(status) <= width else status[: width - 1] + "…"
        head = Spinner("dots12", text=Text(" " + status, style=f"bold {CYAN}"), style=MAGENTA)
        rows = [head]
        if self.show_reasoning and reasoning:
            lines: list[str] = []
            for raw in reasoning.splitlines()[-12:]:
                lines.extend(textwrap.wrap(raw, width) or [""])
            tail = [l for l in lines if l.strip()][-4:]
            rows.append(Text("\n".join(tail), style=f"italic {DIM}", no_wrap=False))
        secs = int(time.time() - self._t0)
        sub = Text(f" {secs}s ", style=f"bold {MAGENTA}")
        title = Text(" thinking " if reasoning and not content.strip() else " working ", style=f"bold {CYAN}")
        return Panel(Group(*rows), title=title, subtitle=sub, border_style=BLUE, padding=(0, 1))

    def __exit__(self, *exc):
        if self.live:
            self.live.stop()
        return False
