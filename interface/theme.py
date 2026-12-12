"""Monochrome terminal theme: white on black, greys for secondary text.

Only status marks (ok / warning / error) keep a colour so they stay readable at a glance.
"""
from __future__ import annotations

from rich.text import Text
from rich.theme import Theme

WHITE = "#ffffff"
GREY = "#a8a8a8"
DIM = "#6e6e6e"
EDGE = "#8a8a8a"          # box borders
ACTIVE_BG = "#f2f2f2"     # inverted (selected) cell background

# Legacy names kept so older imports keep working; all map onto the monochrome palette.
CYAN = WHITE
MAGENTA = WHITE
BLUE = EDGE

GREEN = "#7fd99a"
RED = "#ff6b6b"
YELLOW = "#e6c34a"

# Chat boxes: dark blue around what you type, sky blue around what the agent says.
USER_BG = "#0d2a55"
USER_BORDER = "#3b7ae0"
USER_TEXT = "#ffffff"
AGENT_BORDER = "#7cc8f2"
AGENT_TEXT = "#ffffff"

RICH_THEME = Theme({
    "cd.cyan": f"bold {WHITE}",
    "cd.blue": f"bold {EDGE}",
    "cd.magenta": f"bold {WHITE}",
    "cd.dim": DIM,
    "cd.ok": f"bold {GREEN}",
    "cd.err": f"bold {RED}",
    "cd.warn": f"bold {YELLOW}",
    "cd.title": f"bold {WHITE}",
    "cd.user": f"bold {WHITE}",
    "cd.agent": f"bold {GREY}",
    "cd.tool": f"bold {EDGE}",
})

# ---------------------------------------------------------------- banner art
_FONT = {
    "C": [" ████", "█    ", "█    ", "█    ", " ████"],
    "O": [" ███ ", "█   █", "█   █", "█   █", " ███ "],
    "D": ["████ ", "█   █", "█   █", "█   █", "████ "],
    "E": ["█████", "█    ", "████ ", "█    ", "█████"],
    "R": ["████ ", "█   █", "████ ", "█  █ ", "█   █"],
    "I": ["█████", "  █  ", "  █  ", "  █  ", "█████"],
}
NAME = "CODEDROID"


def _big(text: str = NAME, gap: int = 1) -> list[str]:
    return [(" " * gap).join(_FONT[ch][r] for ch in text) for r in range(5)]


BANNER_BIG = _big()                                   # 5 rows, 53 columns
BANNER = [                                            # 3 rows, 27 columns (narrow screens)
    " ╔═╗╔═╗╔╦╗╔═╗╔╦╗╦═╗╔═╗╦╔╦╗",
    " ║  ║ ║ ║║║╣  ║║╠╦╝║ ║║ ║║",
    " ╚═╝╚═╝═╩╝╚═╝═╩╝╩╚═╚═╝╩═╩╝",
]
BANNER_BIG_SHADES = ["#ffffff", "#ececec", "#cfcfcf", "#b0b0b0", "#8e8e8e"]
BANNER_SHADES = ["#ffffff", "#cfcfcf", "#9a9a9a"]
BANNER_COLORS = BANNER_SHADES


def banner_art(width: int, height: int = 40) -> tuple[list[str], list[str]]:
    """Pick the largest art that fits a panel of `width` columns: (lines, one shade per line)."""
    inner = width - 6                                  # border + padding
    if inner >= len(BANNER_BIG[0]) and height >= 28:
        return BANNER_BIG, BANNER_BIG_SHADES
    if inner >= len(BANNER[0]):
        return BANNER, BANNER_SHADES
    return [NAME], [WHITE]


def banner_text(width: int = 80, height: int = 40) -> Text:
    lines, shades = banner_art(width, height)
    t = Text()
    for line, shade in zip(lines, shades):
        t.append(line + "\n", style=f"bold {shade}")
    return t


def gradient(text: str, colors=(WHITE, GREY, DIM)) -> Text:
    """Spread a white → grey fade over text, character by character."""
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


PT_STYLE = {
    "prompt": f"bold {WHITE}",
    "title": f"bold {WHITE}",
    "hint": DIM,
    "edge": EDGE,
    "cell": WHITE,
    "cell.active": f"bold #000000 bg:{ACTIVE_BG}",
    "cell.hint": DIM,
    "cell.active.hint": f"#3a3a3a bg:{ACTIVE_BG}",
    "blk": f"bold {WHITE}",
    "blk.sel": f"bold #000000 bg:{ACTIVE_BG}",
    "blk.ok": f"bold {GREEN}",
    "blk.fail": f"bold {RED}",
    "blk.body": GREY,
    "toolbar.btn": f"bold #000000 bg:{ACTIVE_BG}",
    "toolbar": f"bg:#1c1c1c {GREY}",
    "toolbar.sep": f"bg:#1c1c1c {DIM}",
    "bottom-toolbar": f"bg:#1c1c1c {GREY}",
    "completion-menu.completion": f"bg:#1c1c1c {GREY}",
    "completion-menu.completion.current": f"bg:{ACTIVE_BG} #000000",
}
