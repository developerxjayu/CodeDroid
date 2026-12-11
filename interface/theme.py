"""Cyberpunk theme: blue / cyan / magenta."""
from __future__ import annotations

from rich.text import Text
from rich.theme import Theme

CYAN = "#00f0ff"
BLUE = "#3d7bff"
MAGENTA = "#ff2bd6"
DIM = "#6b7a99"
GREEN = "#2bff9c"
RED = "#ff4d6d"
YELLOW = "#ffd23f"

RICH_THEME = Theme({
    "cd.cyan": f"bold {CYAN}",
    "cd.blue": f"bold {BLUE}",
    "cd.magenta": f"bold {MAGENTA}",
    "cd.dim": DIM,
    "cd.ok": f"bold {GREEN}",
    "cd.err": f"bold {RED}",
    "cd.warn": f"bold {YELLOW}",
    "cd.title": f"bold {CYAN}",
    "cd.user": f"bold {MAGENTA}",
    "cd.agent": f"bold {CYAN}",
    "cd.tool": f"bold {BLUE}",
})

BANNER = [
    " ╔═╗╔═╗╔╦╗╔═╗╔╦╗╦═╗╔═╗╦╔╦╗",
    " ║  ║ ║ ║║║╣  ║║╠╦╝║ ║║ ║║",
    " ╚═╝╚═╝═╩╝╚═╝═╩╝╩╚═╚═╝╩═╩╝",
]
BANNER_COLORS = [CYAN, BLUE, MAGENTA]


def banner_text() -> Text:
    t = Text()
    for line, color in zip(BANNER, BANNER_COLORS):
        t.append(line + "\n", style=f"bold {color}")
    return t


def gradient(text: str, colors=(CYAN, BLUE, MAGENTA)) -> Text:
    """Spread a colour gradient over text, character by character."""
    out = Text()
    n = max(len(text) - 1, 1)
    stops = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in colors]
    for i, ch in enumerate(text):
        pos = i / n * (len(stops) - 1)
        a = min(int(pos), len(stops) - 2)
        f = pos - a
        rgb = tuple(int(stops[a][k] + (stops[a + 1][k] - stops[a][k]) * f) for k in range(3))
        out.append(ch, style=f"bold #{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}")
    return out


# Each screen gets its own accent colour and frame so menus never look alike.
SECTIONS = {
    "main": {"accent": CYAN, "title": "MAIN MENU", "box": "DOUBLE"},
    "project": {"accent": MAGENTA, "title": "PROJECT MANAGER", "box": "HEAVY"},
    "settings": {"accent": BLUE, "title": "SETTINGS", "box": "ROUNDED"},
    "history": {"accent": "#9d7bff", "title": "HISTORY", "box": "SQUARE"},
    "process": {"accent": "#ff9f43", "title": "BACKGROUND PROCESSES", "box": "HEAVY"},
    "danger": {"accent": RED, "title": "HARD RESET", "box": "HEAVY"},
    "pick": {"accent": CYAN, "title": "", "box": "ROUNDED"},
    "chat": {"accent": MAGENTA, "title": "SESSION", "box": "ROUNDED"},
}

PT_STYLE = {
    "prompt": f"bold {MAGENTA}",
    "title": f"bold {CYAN}",
    "selected": f"bold {CYAN} reverse",
    "option": "",
    "hint": DIM,
    "toolbar": f"bg:#101830 {CYAN}",
    "toolbar.sep": f"bg:#101830 {MAGENTA}",
    "bottom-toolbar": f"bg:#101830 {CYAN}",
    "completion-menu.completion": f"bg:#101830 {CYAN}",
    "completion-menu.completion.current": f"bg:{MAGENTA} #000000",
}
