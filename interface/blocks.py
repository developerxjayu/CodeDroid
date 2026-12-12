"""Collapsible blocks: the ▶ / ▼ sections used for AI thinking, plans, command output and help.

    ▼ ✓ run_command  $ pytest -q              exit 0 · 3 lines
      │ ....
      │ 4 passed in 0.12s
    ▶ Thinking                                 14 lines

`block_lines` lays blocks out as styled segments; the same layout is drawn by Rich (static text) and by
prompt_toolkit (interactive: tap or press Enter on a header to toggle it).
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

from rich.cells import cell_len, set_cell_size
from rich.text import Text

from .theme import ACTIVE_BG, DIM, EDGE, GREEN, GREY, RED, WHITE

Seg = tuple[str, str, "int | None"]


@dataclass
class Block:
    title: str
    body: list[str] = field(default_factory=list)
    meta: str = ""             # right-aligned dim note, e.g. "14 lines"
    mark: str = ""             # "", "ok" or "fail"
    kind: str = "info"         # thinking | plan | command | help | info
    open: bool = False


RICH_KIND = {"bh": f"bold {WHITE}", "bs": f"bold #000000 on {ACTIVE_BG}", "bo": f"bold {GREEN}", "bx": f"bold {RED}",
             "bd": DIM, "bg": EDGE, "bb": GREY, "bt": DIM}
PT_KIND = {"bh": "class:blk", "bs": "class:blk.sel", "bo": "class:blk.ok", "bx": "class:blk.fail",
           "bd": "class:hint", "bg": "class:edge", "bb": "class:blk.body", "bt": "class:hint"}


def count_meta(n: int, unit: str = "line") -> str:
    return f"{n} {unit}{'' if n == 1 else 's'}"


def wrap_body(lines: list[str], width: int) -> list[str]:
    out: list[str] = []
    for raw in lines:
        raw = raw.expandtabs(4).rstrip()
        out.extend(textwrap.wrap(raw, max(width, 8), replace_whitespace=False, drop_whitespace=False,
                                 break_long_words=True) or [""])
    return out


def block_lines(blocks: list[Block], width: int, selected: int | None = None, max_body: int = 30,
                title: str = "") -> tuple[list[list[Seg]], list[int]]:
    """Layout `blocks` for `width` columns. Returns (lines of segments, row number of each block header).

    Segment kinds: bh header, bs selected header, bo/bx ✓/✗ mark, bd meta, bg gutter, bb body, bt note.
    The last tuple item is the block index, so a click anywhere on a block's header or body can toggle it.
    """
    lines: list[list[Seg]] = []
    rows: list[int] = []
    if title:
        lines.append([("bt", fit_to(title, width), None)])
    for i, b in enumerate(blocks):
        rows.append(len(lines))
        hk = "bs" if i == selected else "bh"
        marker = ("▼ " if b.open else "▶ ")
        mark = {"ok": "✓ ", "fail": "✗ "}.get(b.mark, "")
        meta = (b.meta + " ") if b.meta else ""
        room = width - cell_len(marker) - cell_len(mark) - cell_len(meta) - 1
        label = b.title.replace("\n", " ")
        label = label if cell_len(label) <= room else set_cell_size(label, max(room - 1, 1)).rstrip() + "…"
        gap = max(width - cell_len(marker) - cell_len(mark) - cell_len(label) - cell_len(meta), 0)
        mk = hk if i == selected else {"ok": "bo", "fail": "bx"}.get(b.mark, hk)
        lines.append([(hk, marker, i), (mk, mark, i),
                      (hk, label + " " * gap, i), (hk if i == selected else "bd", meta, i)])
        if b.open:
            body = wrap_body(b.body, width - 4)
            shown = body[:max_body]
            for text in shown:
                lines.append([("bg", "  │ ", i), ("bb", text, i)])
            if len(body) > len(shown):
                note = fit_to(f"… {len(body) - len(shown)} more lines (/expand prints all)", max(width - 4, 8))
                lines.append([("bg", "  │ ", i), ("bd", note, i)])
    return lines, rows


def fit_to(text: str, width: int) -> str:
    return text if cell_len(text) <= width else set_cell_size(text, width)


def blocks_rich(lines: list[list[Seg]]) -> Text:
    out = Text(no_wrap=False)
    for n, segs in enumerate(lines):
        for kind, text, _ in segs:
            out.append(text, style=RICH_KIND.get(kind, WHITE))
        if n < len(lines) - 1:
            out.append("\n")
    return out


def blocks_pt(lines: list[list[Seg]], handler_for=None) -> list[tuple]:
    """prompt_toolkit fragments; `handler_for(block_index)` returns a mouse handler (or None)."""
    out: list[tuple] = []
    for n, segs in enumerate(lines):
        for kind, text, idx in segs:
            if not text:
                continue
            style = PT_KIND.get(kind, "")
            handler = handler_for(idx) if (handler_for and idx is not None) else None
            out.append((style, text, handler) if handler else (style, text))
        if n < len(lines) - 1:
            out.append(("", "\n"))
    return out


def toggle_all(blocks: list[Block]) -> bool:
    """Open everything, or close everything when all are already open. Returns the new state."""
    state = not all(b.open for b in blocks)
    for b in blocks:
        b.open = state
    return state
