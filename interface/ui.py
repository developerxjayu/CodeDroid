"""UI primitives: banner, boxed menus (grid + list), prompts, panels, approval dialogs.

Layout of every top-level screen, top to bottom:
    banner box  →  status lines  →  menu box (2x2 grid)  →  panel box (list)  →  chat / output
"""
from __future__ import annotations

from typing import Union

import sys
import time

from rich import box as rich_box
from rich.align import Align
from rich.cells import cell_len, set_cell_size
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from config.settings import TAGLINE, VERSION
from core.executor import strip_tool_blocks  # noqa: F401  (re-exported for the interface)

from .blocks import Block, block_lines, blocks_pt, blocks_rich, toggle_all
from .theme import (ACTIVE_BG, BLUE, CYAN, DIM, EDGE, GREEN, GREY, MAGENTA, PT_STYLE, RED, RICH_THEME, WHITE,
                    YELLOW, banner_art, gradient)

Option = Union[str, tuple]  # label or (label, hint); "|" here fails on Python 3.9
MAX_WIDTH = 140
RICH_STYLE = {"b": EDGE, "c": WHITE, "a": f"bold #000000 on {ACTIVE_BG}", "t": f"bold {WHITE}", "h": DIM,
              "d": DIM, "e": f"#3a3a3a on {ACTIVE_BG}"}
PT_KIND = {"b": "class:edge", "c": "class:cell", "a": "class:cell.active", "t": "class:title", "h": "class:hint",
           "d": "class:cell.hint", "e": "class:cell.active.hint"}


class GoHome(BaseException):
    """Raised by the touch "⌂ Home" button; unwinds every menu back to the home grid."""


def is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


# ====================================================================== pure layout helpers
def fit(text: str, width: int, align: str = "left") -> str:
    """Pad or cut `text` to exactly `width` terminal cells."""
    if width <= 0:
        return ""
    if cell_len(text) > width:
        return set_cell_size(text, width)
    pad = width - cell_len(text)
    if align == "center":
        return " " * (pad // 2) + text + " " * (pad - pad // 2)
    if align == "right":
        return " " * pad + text
    return text + " " * pad


def grid_lines(labels: list[str], width: int, active: int | None, cols: int = 2, cell_h: int = 1,
               title: str = "") -> list[list[tuple[str, str, int | None]]]:
    """A bordered grid of equal cells. Each line is a list of (kind, text, cell_index) segments.

    kinds: 'b' border, 'c' cell, 'a' active (inverted) cell.
    """
    n = len(labels)
    rows = -(-n // cols)
    inner = width - (cols + 1)
    base, extra = divmod(inner, cols)
    widths = [base + (1 if i < extra else 0) for i in range(cols)]

    def hline(left: str, mid: str, right: str, ttl: str = "") -> list:
        s = left
        for ci, w in enumerate(widths):
            bar = "─" * w
            if ttl and ci == 0:
                t = f"─ {ttl} "
                bar = fit(t, w) if cell_len(t) >= w else t + "─" * (w - cell_len(t))
            s += bar + (mid if ci < cols - 1 else right)
        return [("b", s, None)]

    lines = [hline("┌", "┬", "┐", title)]
    for r in range(rows):
        for h in range(cell_h):
            segs: list = [("b", "│", None)]
            for c, w in enumerate(widths):
                i = r * cols + c
                if i < n:
                    text = f"[{i + 1}] {labels[i]}" if h == cell_h // 2 else ""
                    segs.append(("a" if i == active else "c", fit(text, w, "center"), i))
                else:
                    segs.append(("c", " " * w, None))
                segs.append(("b", "│", None))
            lines.append(segs)
        lines.append(hline("├", "┼", "┤") if r < rows - 1 else hline("└", "┴", "┘"))
    return lines


DIALOG_FOOTER = "←/→ move · Enter select · Esc cancel"
MENU_COLS = 3          # square-button menus are always three buttons wide (fewer when there are fewer options)


def wrap_label(text: str, width: int, max_lines: int = 3) -> list[str]:
    """Word-wrap `text` into at most `max_lines` lines of `width` cells; a cut ends with an ellipsis."""
    width = max(width, 2)
    lines: list[str] = []
    cur = ""
    for word in text.split():
        while cell_len(word) > width:                    # one word wider than the button: break it up
            if cur:
                lines.append(cur)
                cur = ""
            head = set_cell_size(word, width).rstrip() or word[0]
            lines.append(head)
            word = word[len(head):]
        if not word:
            continue
        trial = f"{cur} {word}" if cur else word
        if cell_len(trial) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    if not lines:
        return [""]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        if cell_len(last) >= width:
            last = set_cell_size(last, width - 1).rstrip()
        lines[-1] = last + "…"
    return lines


def _separators(widths: list[int]) -> list[int]:
    """x positions (inside the outer border) of the vertical dividers between cells of these widths."""
    out, x = [], 0
    for w in widths[:-1]:
        x += w
        out.append(x)
        x += 1
    return out


def _join_rule(inner: int, up: list[int], down: list[int]) -> str:
    """A horizontal rule where dividers end (┴) from above and/or start (┬) below."""
    chars = ["─"] * inner
    for p in up:
        chars[p] = "┴"
    for p in down:
        chars[p] = "┬" if chars[p] == "─" else "┼"
    return "├" + "".join(chars) + "┤"


def _top_rule(widths: list[int], title: str) -> str:
    inner = sum(widths) + len(widths) - 1
    chars = ["─"] * inner
    for p in _separators(widths):
        chars[p] = "┬"
    head = f"─ {title} " if title else ""
    if cell_len(head) > inner:
        head = set_cell_size(head, inner - 2).rstrip() + "… "
    return "┌" + head + "".join(chars[cell_len(head):]) + "┐"


def menu_layout(labels: list[str], hints: list[str], icons: list[str] | None, width: int, cols: int,
                tall: bool) -> tuple[list[list[tuple[str, bool]]], list[int], list[int]]:
    """Contents (wrapped label lines, then hint lines), column widths and row heights of the button grid."""
    n = len(labels)
    inner = width - (cols + 1)
    base, extra = divmod(inner, cols)
    widths = [base + (1 if i < extra else 0) for i in range(cols)]
    content = []
    for i in range(n):
        room = widths[i % cols] - 2
        icon = icons[i] if icons and i < len(icons) and icons[i] else ""
        rows = [(t, False) for t in wrap_label(f"{icon} {labels[i]}" if icon else labels[i], room, 3)]
        if hints[i]:
            rows += [(t, True) for t in wrap_label(hints[i], room, 2)]
        content.append(rows)
    pad_top = 1 if tall else 0
    heights = []
    for r in range(-(-n // cols)):
        tallest = max(len(c) for c in content[r * cols:(r + 1) * cols])
        heights.append(max(pad_top + tallest, 3 if tall else 1))
    return content, widths, heights


def menu_lines(title: str, labels: list[str], hints: list[str], icons: list[str] | None, sel: int | None,
               width: int, cols: int = MENU_COLS, tall: bool = True, rows: tuple[int, int] | None = None,
               footer: str = "", buttons: list[tuple[str, str]] | None = None) -> list[list[tuple]]:
    """A bordered grid of square buttons: label centred, hint underneath, the selected one inverted.

    Each line is a list of (kind, text, cell_index) segments. kinds: 'b' border, 'c' button, 'a' selected
    button, 'd' hint, 'e' hint of the selected button, 'h' footer text. `rows=(first, stop)` draws only
    that slice of the button rows. `buttons` adds the touch row ([← Back | ⌂ Home]) under the grid.
    """
    cols = max(1, min(cols, len(labels)))
    n = len(labels)
    content, widths, heights = menu_layout(labels, hints, icons, width, cols, tall)
    first, stop = rows if rows else (0, len(heights))
    pad_top = 1 if tall else 0
    inner = width - 2
    lines: list[list[tuple]] = [[("b", _top_rule(widths, title), None)]]
    for r in range(first, stop):
        for h in range(heights[r]):
            segs: list = [("b", "│", None)]
            for c, w in enumerate(widths):
                i = r * cols + c
                if i < n:
                    on = i == sel
                    k = h - pad_top
                    if 0 <= k < len(content[i]):
                        text, is_hint = content[i][k]
                        kind = ("e" if on else "d") if is_hint else ("a" if on else "c")
                    else:
                        text, kind = "", ("a" if on else "c")
                    segs.append((kind, fit(text, w, "center"), i))
                else:
                    segs.append(("c", " " * w, None))
                segs.append(("b", "│", None))
            lines.append(segs)
        if r < stop - 1:
            lines.append([("b", "├" + "┼".join("─" * w for w in widths) + "┤", None)])
    ups = _separators(widths)
    if buttons:                                          # touch row: [← Back | ⌂ Home]
        nb = len(buttons)
        base, extra = divmod(inner - (nb - 1), nb)
        bw = [base + (1 if i < extra else 0) for i in range(nb)]
        lines.append([("b", _join_rule(inner, ups, _separators(bw)), None)])
        row: list = [("b", "│", None)]
        for (key, label), w in zip(buttons, bw):
            row.append(("c", fit(label, w, "center"), key))
            row.append(("b", "│", None))
        lines.append(row)
        lines.append([("b", "└" + "┴".join("─" * w for w in bw) + "┘", None)])
    elif footer:
        lines.append([("b", _join_rule(inner, ups, []), None)])
        lines.append([("b", "│", None), ("h", fit(" " + footer, inner), None), ("b", "│", None)])
        lines.append([("b", "└" + "─" * inner + "┘", None)])
    else:
        lines.append([("b", "└" + "┴".join("─" * w for w in widths) + "┘", None)])
    return lines


def rich_text(lines: list[list[tuple[str, str, int | None]]]) -> Text:
    out = Text(no_wrap=True, overflow="crop")
    for i, segs in enumerate(lines):
        for kind, text, _ in segs:
            out.append(text, style=RICH_STYLE.get(kind, WHITE))
        if i < len(lines) - 1:
            out.append("\n")
    return out


def justify(left: Text, right: Text, width: int) -> Text:
    """`left` flush left, `right` flush right; the right part is dropped when it doesn't fit."""
    gap = width - left.cell_len - right.cell_len
    if gap >= 2:
        return Text.assemble(left, " " * gap, right)
    out = left.copy()
    out.truncate(width, overflow="ellipsis")
    return out


class UI:
    def __init__(self, console: Console | None = None, interactive: bool | None = None):
        self.console = console or Console(theme=RICH_THEME, highlight=False)
        self.interactive = is_interactive() if interactive is None else interactive
        self.eof = False        # stdin exhausted in plain mode, so loops can end
        self.dirty = False      # something worth reading is on screen (don't wipe it unseen)
        self.used_rows = 0      # rows taken by the header drawn by begin_screen (for list paging)
        self.mouse = True       # touch/mouse: tappable Back / Home / Cancel buttons and blocks
        self.can_home = False   # show the "⌂ Home" button (set while inside a section)
        self.defer_blocks = False   # True while a chat prompt can show blocks (else they print inline)
        self.pending_blocks: list[Block] = []   # blocks produced by the last run, shown above the next prompt
        self.last_blocks: list[Block] = []      # the previous run's blocks, for /expand
        self.pending_turn = None                # the last run's Turn: its unprinted boxes sit above the next prompt
        self.last_turn = None                   # the most recent Turn, for /expand
        self._flash: list[tuple[str, str]] = []

    @property
    def width(self) -> int:
        return max(24, min(self.console.size.width, MAX_WIDTH))

    # ------------------------------------------------------------ output
    def print(self, *a, **kw):
        self.dirty = True
        self.console.print(*a, **kw)

    def rule(self, title: str = ""):
        self.console.print(Rule(Text(title, style=f"bold {WHITE}") if title else "", style=EDGE))

    def info(self, msg: str):
        self.dirty = True
        self.console.print(f"[cd.dim][·][/] {escape(msg)}")

    def ok(self, msg: str):
        self.dirty = True
        self.console.print(f"[cd.ok][✓][/] {escape(msg)}")

    def warn(self, msg: str):
        self.dirty = True
        self.console.print(f"[cd.warn][!][/] {escape(msg)}")

    def error(self, msg: str):
        self.dirty = True
        self.console.print(Panel(Text(msg), title=Text(" ✗ Error ", style=f"bold {RED}"), title_align="left",
                                 border_style=RED, padding=(0, 1)))

    def flash(self, msg: str, kind: str = "ok"):
        """A one-line notice shown under the next screen header (survives the screen clear)."""
        self._flash.append((kind, msg))

    def panel(self, body, title: str = "", border: str = EDGE, **kw):
        self.dirty = True
        self.console.print(Panel(body, title=Text(f" {title} ", style=f"bold {WHITE}") if title else None,
                                 title_align="left", border_style=border, padding=(0, 1), **kw))

    def table(self, title: str, columns: list[str], rows: list[list], widths: list[int | None] | None = None):
        self.dirty = True
        t = Table(title=Text(title, style=f"bold {WHITE}"), border_style=EDGE, header_style=f"bold {GREY}",
                  title_justify="left", expand=False, box=rich_box.SQUARE)
        for i, c in enumerate(columns):
            t.add_column(c, max_width=(widths[i] if widths else None), overflow="fold")
        for r in rows:
            t.add_row(*[Text(str(x)) for x in r])
        self.console.print(t)

    def markdown(self, text: str):
        self.dirty = True
        self.console.print(Markdown(text, code_theme="monokai"))

    def diff(self, diff_text: str):
        self.console.print(Syntax(diff_text, "diff", theme="monokai", word_wrap=True))

    # ------------------------------------------------------------ screens
    def _emit(self, renderable):
        """Print a header piece and remember how many rows it used."""
        try:
            self.used_rows += len(self.console.render_lines(renderable, pad=False))
        except Exception:
            self.used_rows += 1
        self.console.print(renderable)

    def banner_panel(self, tagline: str | None = None) -> Panel:
        """Full-width banner box: big CODEDROID art, tagline bottom-left, version tag bottom-right."""
        w = self.width
        art, shades = banner_art(w, self.console.size.height)
        rows = [Align.center(Text(line, style=f"bold {shade}", no_wrap=True)) for line, shade in zip(art, shades)]
        foot = Table.grid(expand=True)
        foot.add_column(justify="left", ratio=1)
        foot.add_column(justify="right")
        foot.add_row(Text((tagline or TAGLINE) if w >= 60 else "", style=DIM, no_wrap=True),
                     Text(f"[◈] CodeDroid {VERSION}", style=GREY, no_wrap=True))
        pad_top = 1 if len(art) > 1 else 0
        return Panel(Group(*([Text("")] * pad_top), *rows, Text(""), foot), box=rich_box.SQUARE,
                     border_style=EDGE, padding=(0, 1), width=w)

    def crumb_bar(self, crumbs: list[str]) -> Panel:
        """One-line header box for sub-screens: CODEDROID ▸ crumb ▸ crumb ........ version."""
        left = Text("CODEDROID", style=f"bold {WHITE}")
        for i, c in enumerate(crumbs):
            left.append(" ▸ ", style=DIM)
            left.append(c, style=f"bold {WHITE}" if i == len(crumbs) - 1 else GREY)
        return Panel(justify(left, Text(f"v{VERSION}", style=DIM), self.width - 4), box=rich_box.SQUARE,
                     border_style=EDGE, padding=(0, 1), width=self.width)

    def menu_box(self, title: str, labels: list[str], active: int | None, cell_h: int = 1) -> Text:
        return rich_text(grid_lines(labels, self.width, active, 2, cell_h, title))

    def begin_screen(self, section: str, crumbs: list[str], lines: list | None = None,
                     tagline: str | None = None, banner: bool = False,
                     menu: tuple[str, list[str], int | None] | None = None) -> str:
        """Clear the screen and draw the header.

        banner=True draws the big banner box, otherwise a one-line crumb bar. `lines` (status text) go
        under it; `menu=(title, labels, active)` draws the static menu grid with `active` inverted.
        If something readable was printed since the last screen, wait for Enter first so it is not wiped.
        """
        if self.dirty and self.interactive:
            self.pause()
        self.dirty = False
        if self.console.is_terminal:
            self.console.clear()
        self.used_rows = 0
        self._emit(self.banner_panel(tagline) if banner else self.crumb_bar(crumbs))
        for line in lines or []:
            self._emit(line)
        if menu:
            self._emit(self.menu_box(*menu))
        while self._flash:
            kind, msg = self._flash.pop(0)
            sym, color = {"ok": ("✓", GREEN), "warn": ("!", YELLOW), "error": ("✗", RED)}.get(kind, ("·", GREY))
            self._emit(Text(f" [{sym}] {msg}", style=f"bold {color}"))
        return WHITE

    # ------------------------------------------------------------ input
    def ask(self, message: str, default: str = "", secret: bool = False) -> str | None:
        """Free text prompt. Returns None on Ctrl-C/Ctrl-D."""
        if not self.interactive:
            try:
                val = input(f"{message} [{default}]: " if default else f"{message}: ")
            except EOFError:
                self.eof = True
                return None
            except KeyboardInterrupt:
                return None
            return val.strip() or default
        from prompt_toolkit import prompt
        from prompt_toolkit.application import get_app
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.mouse_events import MouseEventType
        from prompt_toolkit.styles import Style

        def cancel(ev):
            if ev.event_type == MouseEventType.MOUSE_UP:
                get_app().exit(exception=KeyboardInterrupt)
                return None
            return NotImplemented

        def toolbar():
            frags = [("class:toolbar", " ")]
            if self.mouse:
                frags += [("class:toolbar.btn", " ✗ Cancel ", cancel), ("class:toolbar", "  ")]
            return frags + [("class:toolbar", "Enter confirm · Esc cancel ")]

        kb = KeyBindings()

        @kb.add("escape", eager=True)
        def _(e):
            e.app.exit(exception=KeyboardInterrupt)

        try:
            val = prompt([("class:prompt", f"{message} "), ("class:hint", f"[{default}] " if default else ""),
                          ("class:prompt", "❯ ")], style=Style.from_dict(PT_STYLE), is_password=secret,
                         bottom_toolbar=toolbar, key_bindings=kb, mouse_support=self.mouse)
        except (EOFError, KeyboardInterrupt):
            return None
        return val.strip() or default

    def pause(self, msg: str = "Press Enter to continue…"):
        if not self.interactive:
            return
        try:
            self.console.print(f"[cd.dim]{msg}[/]", end="")
            input()
        except (EOFError, KeyboardInterrupt):
            pass

    def confirm(self, question: str, default: bool = False) -> bool:
        if not self.interactive:
            try:
                raw = input(f"{question} [{'Y/n' if default else 'y/N'}]: ").strip().lower()
            except EOFError:
                self.eof = True
                return default
            except KeyboardInterrupt:
                return False
            return default if not raw else raw in ("y", "yes")
        idx = self.select(question, ["Yes", "No"], default=0 if default else 1, cancel_value=None, nav=False,
                          footer=DIALOG_FOOTER)
        return idx == 0

    @staticmethod
    def _split(options: list[Option]) -> tuple[list[str], list[str]]:
        labels = [o[0] if isinstance(o, tuple) else o for o in options]
        hints = [o[1] if isinstance(o, tuple) and len(o) > 1 else "" for o in options]
        return labels, hints

    def select(self, title: str, options: list[Option], default: int = 0, cancel_value=None,
               footer: str = "↑/↓/←/→ move · Enter select · Esc back",
               accent: str = WHITE, icons: list[str] | None = None,
               back: str | None = "← Back", nav: bool = True):
        """Menu of square buttons, three to a row. Returns the chosen index, or cancel_value on Esc/q/Back.

        With touch on, a button row under the grid offers `back` (returns cancel_value) and, inside a
        section, "⌂ Home" (raises GoHome). Pass nav=False for yes/no style dialogs.
        """
        labels, hints = self._split(options)
        if not labels:
            return cancel_value
        if not self.interactive:
            return self._select_plain(title, labels, hints, default, cancel_value)
        return self._select_tui(title, labels, hints, default, cancel_value, footer, accent, icons,
                                back if nav else None, nav)

    def grid_select(self, title: str, options: list[Option], default: int = 0, cancel_value=None,
                    footer: str = "←/→/↑/↓ move · Enter select · 1-4 jump · tap a cell"):
        """The 2-column menu grid (Chat / Projects / Settings / Exit). Returns index or cancel_value."""
        labels, hints = self._split(options)
        if not labels:
            return cancel_value
        if not self.interactive:
            return self._select_plain(title, labels, hints, default, cancel_value)
        return self._grid_tui(title, labels, default, cancel_value, footer)

    def _select_plain(self, title, labels, hints, default, cancel_value):
        self.console.print(Text(title, style=f"bold {WHITE}"))
        for i, (l, h) in enumerate(zip(labels, hints), 1):
            self.console.print(f"  {i}. {l}" + (f"  - {h}" if h else ""), markup=False)
        try:
            raw = input(f"Choose 1-{len(labels)} [{default + 1}] (q = back): ").strip()
        except EOFError:
            self.eof = True
            return cancel_value
        except KeyboardInterrupt:
            return cancel_value
        if raw == "":
            return default
        if raw.lower() in ("q", "b", "back", "0"):
            return cancel_value
        if raw.isdigit() and 1 <= int(raw) <= len(labels):
            return int(raw) - 1
        return cancel_value

    @staticmethod
    def _pt_fragments(lines):
        out = []
        for i, segs in enumerate(lines):
            for kind, text, idx in segs:
                if text:
                    out.append((PT_KIND.get(kind, ""), text, idx))
            if i < len(lines) - 1:
                out.append(("", "\n", None))
        return out

    def _grid_tui(self, title, labels, default, cancel_value, footer):
        from prompt_toolkit import Application
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Layout, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.mouse_events import MouseEventType
        from prompt_toolkit.styles import Style

        n = len(labels)
        state = {"i": min(max(default, 0), n - 1)}
        width = self.width
        free = self.console.size.height - self.used_rows
        cell_h = 3 if free >= 20 else 1            # tall, touch-friendly cells when there is room
        app_ref: dict = {}

        def click(idx):
            def handler(ev):
                if ev.event_type == MouseEventType.MOUSE_UP:
                    app_ref["app"].exit(result=idx)
                    return None
                return NotImplemented
            return handler

        def render():
            frags = []
            for style, text, idx in self._pt_fragments(grid_lines(labels, width, state["i"], 2, cell_h, title)):
                frags.append((style, text, click(idx)) if idx is not None else (style, text))
            frags.append(("class:hint", f"\n {footer}"))
            return FormattedText(frags)

        kb = KeyBindings()
        cols = 2

        @kb.add("left")
        @kb.add("h")
        @kb.add("s-tab")
        def _(e):
            state["i"] = (state["i"] - 1) % n

        @kb.add("right")
        @kb.add("l")
        @kb.add("tab")
        def _(e):
            state["i"] = (state["i"] + 1) % n

        @kb.add("up")
        @kb.add("k")
        def _(e):
            state["i"] = (state["i"] - cols) % n

        @kb.add("down")
        @kb.add("j")
        def _(e):
            state["i"] = (state["i"] + cols) % n

        for d in "123456789":
            @kb.add(d)
            def _(e, d=d):
                if int(d) <= n:
                    e.app.exit(result=int(d) - 1)

        @kb.add("enter")
        def _(e):
            e.app.exit(result=state["i"])

        @kb.add("escape", eager=True)
        @kb.add("q")
        @kb.add("c-c")
        @kb.add("c-d")
        def _(e):
            e.app.exit(result=cancel_value)

        rows = -(-n // cols)
        height = 2 + rows * cell_h + (rows - 1) + 1
        app = Application(layout=Layout(Window(FormattedTextControl(render), always_hide_cursor=True, height=height)),
                          key_bindings=kb, style=Style.from_dict(PT_STYLE), full_screen=False,
                          erase_when_done=True, mouse_support=self.mouse)
        app_ref["app"] = app
        try:
            return app.run()
        except (EOFError, KeyboardInterrupt):
            return cancel_value

    def _select_tui(self, title, labels, hints, default, cancel_value, footer, accent, icons, back="← Back", nav=True):
        from prompt_toolkit import Application
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Layout, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.mouse_events import MouseEventType
        from prompt_toolkit.styles import Style

        n = len(labels)
        cols = min(MENU_COLS, n)
        state = {"i": min(max(default, 0), n - 1), "r0": 0, "page": 1}
        width = self.width
        buttons = []
        if nav and self.mouse:
            if back:
                buttons.append(("back", back))
            if self.can_home:
                buttons.append(("home", "⌂ Home"))
        avail = max(4, self.console.size.height - self.used_rows - 7)    # lines left for button rows
        # Tall, touch-friendly buttons when there is room for a few rows of them, compact ones otherwise.
        tall = True
        _, _, heights = menu_layout(labels, hints, icons, width, cols, True)
        if (avail + 1) // 4 < min(len(heights), 3):
            tall = False
            _, _, heights = menu_layout(labels, hints, icons, width, cols, False)
        nrows = len(heights)
        style = dict(PT_STYLE)
        if accent and accent != WHITE:                            # approval dialogs tint the selection
            style.update({"cell.active": f"bold #000000 bg:{accent}", "cell.active.hint": f"#2a2a2a bg:{accent}",
                          "edge": accent})
        app_ref: dict = {}

        def window_end(r0):
            used, r = 0, r0
            while r < nrows:
                need = heights[r] + (1 if r > r0 else 0)
                if r > r0 and used + need > avail:
                    break
                used += need
                r += 1
            return r

        def handler_for(idx):
            def handler(ev):
                if ev.event_type == MouseEventType.MOUSE_UP:
                    app_ref["app"].exit(result=idx)           # int = button, "back" / "home" = touch row
                    return None
                if isinstance(idx, str):
                    return NotImplemented
                if ev.event_type == MouseEventType.SCROLL_UP:
                    vmove(-1)
                    return None
                if ev.event_type == MouseEventType.SCROLL_DOWN:
                    vmove(1)
                    return None
                return NotImplemented
            return handler

        def vmove(step):
            i = state["i"]
            j = i + step * cols
            if 0 <= j < n:
                state["i"] = j
            elif step > 0:                                        # off the bottom: wrap to the top, same column
                state["i"] = i % cols
            else:                                                 # off the top: wrap to the bottom, same column
                last = ((n - 1) // cols) * cols + i % cols
                state["i"] = last if last < n else last - cols

        def render():
            sel_row = state["i"] // cols
            if sel_row < state["r0"]:
                state["r0"] = sel_row
            while sel_row >= window_end(state["r0"]):
                state["r0"] += 1
            r0 = state["r0"]
            r1 = window_end(r0)
            state["page"] = max(1, r1 - r0)
            head = title
            if r1 - r0 < nrows:                                   # scrolled: show where we are
                head = f"{title} · {r0 * cols + 1}–{min(r1 * cols, n)} of {n}"
            lines = menu_lines(head, labels, hints, icons, state["i"], width, cols, tall, (r0, r1),
                               "" if buttons else footer, buttons)
            frags = []
            for st, text, idx in self._pt_fragments(lines):
                frags.append((st, text, handler_for(idx)) if idx is not None else (st, text))
            if buttons:
                frags.append(("class:hint", "\n " + fit(footer, width - 2).rstrip()))
            return FormattedText(frags)

        kb = KeyBindings()

        @kb.add("left")
        @kb.add("h")
        @kb.add("s-tab")
        def _(e):
            state["i"] = (state["i"] - 1) % n

        @kb.add("right")
        @kb.add("l")
        @kb.add("tab")
        def _(e):
            state["i"] = (state["i"] + 1) % n

        @kb.add("up")
        @kb.add("k")
        def _(e):
            vmove(-1)

        @kb.add("down")
        @kb.add("j")
        def _(e):
            vmove(1)

        @kb.add("pageup")
        def _(e):
            state["i"] = max(0, state["i"] - state["page"] * cols)

        @kb.add("pagedown")
        def _(e):
            state["i"] = min(n - 1, state["i"] + state["page"] * cols)

        @kb.add("home")
        def _(e):
            state["i"] = 0

        @kb.add("end")
        def _(e):
            state["i"] = n - 1

        @kb.add("enter")
        def _(e):
            e.app.exit(result=state["i"])

        @kb.add("escape", eager=True)
        @kb.add("q")
        @kb.add("backspace")
        @kb.add("c-c")
        @kb.add("c-d")
        def _(e):
            e.app.exit(result="back")

        height = max(len(menu_lines(title, labels, hints, icons, 0, width, cols, tall, (r0, window_end(r0)),
                                    "" if buttons else footer, buttons)) for r0 in range(nrows)) \
            + (1 if buttons else 0) + 1
        app = Application(layout=Layout(Window(FormattedTextControl(render), always_hide_cursor=True, height=height)),
                          key_bindings=kb, style=Style.from_dict(style), full_screen=False,
                          erase_when_done=True, mouse_support=self.mouse)
        app_ref["app"] = app
        try:
            res = app.run()
        except (EOFError, KeyboardInterrupt):
            return cancel_value
        if res == "home":
            raise GoHome()
        return cancel_value if res == "back" else res

    def filter_select(self, title: str, options: list[str], threshold: int = 15):
        """For long lists (models): optional substring filter, then arrow-key select. Returns str|None."""
        items = list(options)
        while len(items) > threshold:
            q = self.ask(f"{len(items)} items. Filter (blank = show all)", default="")
            if q is None:
                return None
            if not q:
                break
            narrowed = [o for o in items if q.lower() in o.lower()]
            if not narrowed:
                self.warn(f"Nothing matches '{q}'.")
                continue
            items = narrowed
        idx = self.select(title, items)
        return None if idx is None else items[idx]

    # ------------------------------------------------------------ collapsible blocks
    def add_block(self, block: Block) -> None:
        """Queue a block above the next chat prompt (tap ▶ to open it); print it inline when there is no prompt."""
        if self.interactive and self.defer_blocks:
            self.pending_blocks.append(block)
        else:
            b = Block(**{**block.__dict__, "open": True})
            lines, _ = block_lines([b], self.width)
            self.dirty = True
            self.console.print(blocks_rich(lines))

    def print_blocks_collapsed(self, blocks: list[Block]) -> None:
        """Print blocks as they currently are (closed ones stay closed): freezing a prompt's blocks window."""
        lines, _ = block_lines(blocks, self.width)
        self.console.print(blocks_rich(lines))

    def print_blocks(self, blocks: list[Block]) -> None:
        """Print blocks fully expanded (the /expand command and non-interactive mode)."""
        for b in blocks:
            lines, _ = block_lines([Block(**{**b.__dict__, "open": True})], self.width, max_body=10 ** 6)
            self.console.print(blocks_rich(lines))

    def blocks_viewer(self, title: str, blocks: list[Block]) -> None:
        """Full-screen list of collapsible sections: tap / Enter a header to open or close it."""
        if not self.interactive:
            self.print_blocks(blocks)
            return
        from prompt_toolkit import Application
        from prompt_toolkit.application import get_app
        from prompt_toolkit.data_structures import Point
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import HSplit, Layout, ScrollOffsets, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.mouse_events import MouseEventType
        from prompt_toolkit.styles import Style

        state = {"i": 0, "rows": [0] * len(blocks)}

        def width():
            try:
                return get_app().output.get_size().columns
            except Exception:
                return self.width

        def click(idx):
            def handler(ev):
                if ev.event_type == MouseEventType.MOUSE_UP:
                    state["i"] = idx
                    blocks[idx].open = not blocks[idx].open
                    return None
                return NotImplemented
            return handler

        def render():
            lines, rows = block_lines(blocks, width(), selected=state["i"], max_body=10 ** 6)
            state["rows"] = rows
            return FormattedText(blocks_pt(lines, click))

        def cursor():
            rows = state["rows"]
            return Point(0, rows[state["i"]] if rows else 0)

        def button(label, fn):
            def handler(ev):
                if ev.event_type == MouseEventType.MOUSE_UP:
                    fn()
                    return None
                return NotImplemented
            return ("class:toolbar.btn", f" {label} ", handler)

        def nav():
            frags = [("class:toolbar", " ")]
            if self.mouse:
                frags += [button("← Back", lambda: get_app().exit()), ("class:toolbar", " "),
                          button("▾ Open all", lambda: [setattr(b, "open", True) for b in blocks]),
                          ("class:toolbar", " "),
                          button("▴ Close all", lambda: [setattr(b, "open", False) for b in blocks]),
                          ("class:toolbar", " ")]
            return FormattedText(frags + [("class:toolbar", "↑/↓ move · Enter open/close · Esc back ")])

        kb = KeyBindings()
        n = len(blocks)

        @kb.add("up")
        @kb.add("k")
        def _(e):
            state["i"] = max(0, state["i"] - 1)

        @kb.add("down")
        @kb.add("j")
        def _(e):
            state["i"] = min(n - 1, state["i"] + 1)

        @kb.add("enter")
        @kb.add("space")
        @kb.add("right")
        def _(e):
            blocks[state["i"]].open = not blocks[state["i"]].open

        @kb.add("a")
        def _(e):
            toggle_all(blocks)

        @kb.add("escape", eager=True)
        @kb.add("q")
        @kb.add("left")
        @kb.add("backspace")
        @kb.add("c-c")
        @kb.add("c-d")
        def _(e):
            e.app.exit()

        body = Window(FormattedTextControl(render, focusable=True, get_cursor_position=cursor), wrap_lines=False,
                      always_hide_cursor=True, scroll_offsets=ScrollOffsets(top=1, bottom=2))
        root = HSplit([Window(FormattedTextControl([("class:title", f" {title}")]), height=1),
                       Window(height=1, char="─", style="class:edge"), body,
                       Window(FormattedTextControl(nav), height=1, style="class:toolbar")])
        app = Application(layout=Layout(root, focused_element=body), key_bindings=kb, full_screen=True,
                          style=Style.from_dict(PT_STYLE), mouse_support=self.mouse)
        try:
            app.run()
        except (EOFError, KeyboardInterrupt):
            pass

    # ------------------------------------------------------------ approvals
    def approve(self, kind: str, summary: str, detail: str = "", allow_session: bool = True) -> str:
        """Show an approval dialog. Returns 'yes', 'no' or 'session' (auto-approve edits)."""
        color = {"destructive": RED, "command": YELLOW, "edit": WHITE}.get(kind, WHITE)
        title = {"destructive": "⚠ DESTRUCTIVE ACTION", "command": "Run this command?",
                 "edit": "Change this file?"}.get(kind, "Approval")
        parts = [Text(summary, style="bold")]
        if detail:
            parts.append(Text(""))
            parts.append(Syntax(detail, "diff", theme="monokai", word_wrap=True)
                         if detail.lstrip().startswith(("---", "@@")) else Text(detail, style=GREY))
        self.console.print(Panel(Group(*parts), title=Text(f" {title} ", style=f"bold {color}"),
                                 title_align="left", border_style=color, padding=(0, 1)))
        opts: list = ["Yes, do it", "No, skip"]
        if allow_session and kind == "edit":
            opts.append(("Yes, all edits", "this session"))
        idx = self.select("Approve?", opts, default=1, cancel_value=1, accent=color, nav=False, footer=DIALOG_FOOTER)
        return {0: "yes", 1: "no", 2: "session"}.get(idx, "no")
