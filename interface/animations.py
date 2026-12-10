"""Boot sequence, spinners and progress helpers."""
from __future__ import annotations

import time
from contextlib import contextmanager

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.text import Text

from .theme import BANNER, BANNER_COLORS, BLUE, CYAN, MAGENTA, gradient

GLITCH = "▒░▓█▌▐╳#%&@"


def boot_sequence(console: Console, steps: list[tuple[str, callable]], version: str, tagline: str,
                  animate: bool = True) -> None:
    """Glitch-reveal the banner, then run init steps under a progress bar."""
    if animate and console.is_terminal:
        import random
        rnd = random.Random(7)
        with Live(console=console, refresh_per_second=24, transient=True) as live:
            for frame in range(7):
                lines = Text()
                for line, color in zip(BANNER, BANNER_COLORS):
                    shown = "".join(
                        ch if (ch == " " or rnd.random() < (frame + 1) / 7) else rnd.choice(GLITCH) for ch in line)
                    lines.append(shown + "\n", style=f"bold {color}")
                live.update(lines)
                time.sleep(0.07)
    from .theme import banner_text
    console.print(banner_text(), end="")
    console.print(gradient(f" v{version} · {tagline}"))
    console.print()

    progress = Progress(SpinnerColumn(style=MAGENTA), TextColumn("[cd.cyan]{task.description}"),
                        BarColumn(bar_width=18, complete_style=CYAN, finished_style=BLUE, style="#1b2540"),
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
    """Live panel showing the tail of a streaming response with a token counter."""

    def __init__(self, console: Console, title: str = "CodeDroid", enabled: bool = True):
        self.console = console
        self.title = title
        self.enabled = enabled and console.is_terminal
        self.buf = ""
        self.live: Live | None = None
        self._last = 0.0

    def __enter__(self):
        if self.enabled:
            self.live = Live(self._render(), console=self.console, refresh_per_second=12, transient=True)
            self.live.start()
        return self

    def feed(self, text: str) -> None:
        self.buf += text
        if self.live and time.time() - self._last > 0.08:
            self._last = time.time()
            self.live.update(self._render())

    def _render(self):
        tail = self.buf.splitlines()[-6:]
        width = max(self.console.size.width - 6, 20)
        body = Text("\n".join(l[:width] for l in tail) or "…", style="#9fb4d9", no_wrap=True, overflow="ellipsis")
        sub = Text(f" {len(self.buf.split())} words ", style=f"bold {MAGENTA}")
        return Panel(Group(body), title=Text(f" {self.title} ", style=f"bold {CYAN}"), subtitle=sub,
                     border_style=BLUE, padding=(0, 1))

    def __exit__(self, *exc):
        if self.live:
            self.live.stop()
        return False
