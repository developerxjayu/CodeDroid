"""A chat turn as a stack of boxes.

    ╭ you ─────────────────────────────╮        dark blue: what you typed
    │ build me a readme                │
    ╰──────────────────────────────────╯
    ╭ codedroid ───────────────────────╮        sky blue: one box per stretch of work + the message it ended with
    │ ▶ Worked • 3 steps • 4 tool calls ● 1m 02sec
    │ I wrote the README. Next I will add tests.
    ╰──────────────────────────────────╯
    ╭──────────────────────────────────╮
    │ ▼ Working... • 1 step • 2 tool calls ● 8sec
    │    ▶ Thought ▪ 2.1sec
    │    ▶ used tool run_command  $ pytest ▪ 5.3sec
    │    ▶ Thinking...
    ╰──────────────────────────────────╯

`Turn` is plain data that the agent's events update (no I/O). `layout` turns boxes into styled lines; the same
lines are drawn by Rich (static scrollback) and by prompt_toolkit (live, tappable).
"""
from __future__ import annotations

import io
import json
import textwrap
import time
from dataclasses import dataclass, field
from functools import lru_cache

from rich.cells import cell_len, set_cell_size
from rich.color import ColorType
from rich.console import Console
from rich.markdown import Markdown
from rich.style import Style
from rich.text import Text

from core.executor import split_think, strip_tool_blocks

from .theme import (AGENT_BORDER, AGENT_TEXT, DIM, EDGE, GREEN, GREY, RED, USER_BG, USER_BORDER, USER_TEXT, WHITE,
                    YELLOW)

Target = tuple  # ("box", i) | ("entry", i, j)
Frag = tuple    # (Style, text, Target | None)

ENTRY_BODY_ROWS = 12          # rows of an opened entry shown in the live view (full text: /expand)
MAX_BODY_LINES = 400          # lines kept per entry
MAX_USER_ROWS = 30

# ---------------------------------------------------------------- styles
S_UB = Style(color=USER_BORDER, bgcolor=USER_BG)
S_UT = Style(color=USER_TEXT, bgcolor=USER_BG)
S_UL = Style(color=USER_BORDER, bgcolor=USER_BG, bold=True)
S_AB = Style(color=AGENT_BORDER)
S_AL = Style(color=AGENT_BORDER, bold=True)
S_HEAD = Style(color=AGENT_BORDER, bold=True)
S_SEL = Style(color="#00121f", bgcolor=AGENT_BORDER, bold=True)
S_META = Style(color=GREY)
S_ENTRY = Style(color=WHITE)
S_BODY = Style(color=GREY)
S_GUT = Style(color=EDGE)
S_DIM = Style(color=DIM)
S_OK = Style(color=GREEN, bold=True)
S_BAD = Style(color=RED, bold=True)
S_WARN = Style(color=YELLOW, bold=True)
S_MSG = Style(color=AGENT_TEXT)
S_NONE = Style()

STATE_LABEL = {"working": "Working...", "worked": "Worked", "stopped": "Stopped", "failed": "Failed",
               "paused": "Paused", "cancelled": "Cancelled"}
STATE_STYLE = {"stopped": S_BAD, "failed": S_BAD, "paused": S_WARN, "cancelled": S_WARN}


# ---------------------------------------------------------------- model
@dataclass
class Entry:
    kind: str                       # thinking | thought | tool | plan | notice | error
    title: str = ""
    detail: str = ""                # a tool's target, e.g. "$ pytest -q"
    body: list[str] = field(default_factory=list)
    t0: float = 0.0
    t1: float | None = None
    ok: bool | None = None
    open: bool = False

    @property
    def running(self) -> bool:
        return self.t1 is None and self.kind in ("thinking", "tool")

    def seconds(self, now: float) -> float:
        return max((self.t1 if self.t1 is not None else now) - self.t0, 0.0)


@dataclass
class Box:
    t0: float
    entries: list[Entry] = field(default_factory=list)
    message: str = ""               # the finished reply text shown to the user
    alert: tuple[str, str] | None = None   # (state, text) when the run stopped here
    steps: int = 0
    tool_calls: int = 0
    t1: float | None = None
    state: str = "working"
    open: bool = False
    status: str = ""                # transient one-liner while working (retry notice, ...)
    stream: str = ""                # raw text streamed so far by the current reply
    reasoning: str = ""             # reasoning streamed so far by the current reply

    @property
    def closed(self) -> bool:
        return self.state != "working"

    @property
    def has_header(self) -> bool:
        return bool(self.entries) or self.state == "working"

    def seconds(self, now: float) -> float:
        return max((self.t1 if self.t1 is not None else now) - self.t0, 0.0)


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
    return json.dumps(args)[:limit] if args else ""


class Turn:
    """One user request and everything the agent did about it. Updated by `apply(event, payload)`."""

    def __init__(self, prompt: str = "", now: float | None = None, clock=time.monotonic):
        self.prompt = prompt
        self.clock = clock
        self.t0 = clock() if now is None else now
        self.boxes: list[Box] = []
        self.committed = 0          # boxes already printed to the scrollback
        self._think: Entry | None = None
        self._tool: Entry | None = None

    # ---- helpers
    def active(self) -> Box | None:
        return self.boxes[-1] if self.boxes and not self.boxes[-1].closed else None

    def _box(self) -> Box:
        b = self.active()
        if b is None:
            b = Box(t0=self.clock())
            self.boxes.append(b)
        return b

    def _close(self, box: Box, state: str = "worked") -> None:
        now = self.clock()
        for e in box.entries:
            if e.t1 is None and e.kind in ("thinking", "tool"):
                e.t1 = now
                if e.kind == "tool":
                    e.ok = False if state != "worked" else e.ok
        box.state, box.t1, box.status, box.stream, box.reasoning = state, now, "", "", ""
        self._think = self._tool = None

    def tool_total(self) -> int:
        return sum(b.tool_calls for b in self.boxes)

    def step_total(self) -> int:
        return sum(b.steps for b in self.boxes)

    # ---- agent events
    def apply(self, kind: str, p: dict) -> None:
        now = self.clock()
        if kind == "status":
            box = self._box()
            self._think = Entry("thinking", p.get("text", "Working…").rstrip("…").rstrip(".") + "...", t0=now)
            box.entries.append(self._think)
        elif kind == "plan":
            box = self._box()
            self._end_think(now, keep=False)
            if len(p["tasks"]) >= 2:
                box.entries.append(Entry("plan", "Plan", f"{len(p['tasks'])} steps",
                                         [f"{i}. {t}" for i, t in enumerate(p["tasks"], 1)], t0=now, t1=now))
        elif kind == "step":
            box = self._box()
            self._end_think(now, keep=False)
            box.steps += 1
            box.stream = box.reasoning = ""
            self._think = Entry("thinking", "Thinking...", t0=now)
            box.entries.append(self._think)
        elif kind == "token":
            self._box().stream += p["text"]
        elif kind == "reasoning":
            self._box().reasoning += p["text"]
        elif kind == "retry":
            box = self._box()
            err = " ".join(str(p.get("error", "")).split())
            err = err if len(err) <= 160 else err[:159] + "…"
            line = f"{err} — retry {p['attempt']}/{p['max']} in {p['delay']:.0f}s"
            box.status = line
            box.stream = box.reasoning = ""
            box.entries.append(Entry("notice", "retry", line, t0=now, t1=now, ok=False))
        elif kind == "assistant_done":
            box = self._box()
            reasoning = (p.get("reasoning") or "").strip()
            self._end_think(now, keep=bool(reasoning), reasoning=reasoning)
            box.stream = box.reasoning = ""
            prose = strip_tool_blocks(p.get("text", "")).strip()
            if prose:                                   # the reply talks to the user: this box is finished
                box.message = prose
                self._close(box)
        elif kind == "tool_call":
            box = self._box()
            self._end_think(now, keep=False)
            box.tool_calls += 1
            self._tool = Entry("tool", p["name"], brief(p["name"], p.get("args", {})), t0=now)
            box.entries.append(self._tool)
            box.status = ""
        elif kind == "tool_result":
            e = self._tool
            if e is None or e.t1 is not None:
                e = Entry("tool", p["name"], t0=now)
                self._box().entries.append(e)
            lines = (p.get("output") or "").replace("\r", "").splitlines()
            e.t1, e.ok = now, bool(p.get("ok"))
            e.body = (lines[-MAX_BODY_LINES:] if len(lines) > MAX_BODY_LINES else lines) or ["(no output)"]
            self._tool = None
        elif kind == "warning":
            box = self._box()
            box.status = p["text"]
            box.entries.append(Entry("notice", "warning", p["text"], t0=now, t1=now, ok=None))
        elif kind == "error":
            box = self._box()
            box.status = ""
            box.entries.append(Entry("error", "error", p["text"], t0=now, t1=now, ok=False))

    def add_output(self, line: str) -> None:
        """A line of live command output for the tool that is running right now."""
        e = self._tool
        if e is not None and e.t1 is None:
            e.body.append(line.rstrip("\n").rstrip("\r")[:400])
            if len(e.body) > MAX_BODY_LINES:
                del e.body[: len(e.body) - MAX_BODY_LINES]

    def _end_think(self, now: float, keep: bool, reasoning: str = "") -> None:
        e, self._think = self._think, None
        if e is None:
            return
        if keep and reasoning:                          # a thought worth showing
            e.kind, e.title, e.t1 = "thought", "Thought", now
            e.body = reasoning.splitlines()[-MAX_BODY_LINES:]
        else:
            for box in self.boxes:
                if e in box.entries:
                    box.entries.remove(e)

    def finish(self, status: str, summary: str, shown: bool) -> None:
        """The run is over. `shown`: the final reply was already displayed as a box message."""
        now = self.clock()
        box = self.active()
        if box is not None:
            self._end_think(now, keep=False)
        state = {"finished": "worked", "max_steps": "paused", "aborted": "stopped", "error": "failed",
                 "cancelled": "cancelled"}.get(status, "worked")
        if status == "finished":
            last = self.boxes[-1].message.strip() if self.boxes else ""
            if summary and not shown and summary.strip() != last:      # not a repeat of what was just said
                box = box or self._box()
                box.message = summary.strip()
            if box is not None:
                self._close(box, "worked")
        else:
            box = box or self._box()
            box.alert = (state, summary)
            self._close(box, state)
        for b in list(self.boxes):                      # a trailing box with nothing in it is just noise
            if b.closed and not (b.entries or b.message or b.alert):
                self.boxes.remove(b)

    def cancel_running(self) -> None:
        if self.active() is not None:
            self._close(self.active(), "cancelled")

    # ---- toggling
    def toggle(self, target: Target) -> None:
        if not target:
            return
        if target[0] == "box" and target[1] < len(self.boxes):
            b = self.boxes[target[1]]
            b.open = not b.open
        elif target[0] == "entry" and target[1] < len(self.boxes) and target[2] < len(self.boxes[target[1]].entries):
            e = self.boxes[target[1]].entries[target[2]]
            e.open = not e.open

    def toggle_all(self) -> bool:
        """Open every box and entry, or close them all when everything is already open."""
        state = not all(b.open for b in self.boxes if b.has_header)
        for b in self.boxes:
            b.open = state
        return state


# ---------------------------------------------------------------- formatting
def fmt_total(seconds: float) -> str:
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}h {s % 3600 // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m {s % 60:02d}sec"
    return f"{s}sec"


def fmt_short(seconds: float) -> str:
    if seconds < 10:
        return f"{seconds:.1f}sec"
    return fmt_total(seconds)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def header_text(box: Box, now: float) -> str:
    label = STATE_LABEL.get(box.state, box.state.title())
    return (f"{label} • {_plural(box.steps, 'step')} • {_plural(box.tool_calls, 'tool call')} "
            f"● {fmt_total(box.seconds(now))}")


def entry_label(e: Entry) -> str:
    if e.kind == "tool":
        return (f"using tool {e.title}…" if e.running else f"used tool {e.title}")
    if e.kind == "thinking":
        return e.title
    if e.kind == "thought":
        return "Thought"
    if e.kind == "plan":
        return "Plan"
    if e.kind == "notice":
        return "⚠ " + e.title
    return "✗ " + e.title


# ---------------------------------------------------------------- low-level line building
def _fit(text: str, width: int) -> str:
    text = text.replace("\n", " ")
    return text if cell_len(text) <= width else set_cell_size(text, max(width - 1, 1)).rstrip() + "…"


def _wrap(text: str, width: int) -> list[str]:
    out: list[str] = []
    for raw in text.expandtabs(4).splitlines() or [""]:
        raw = raw.rstrip()
        if cell_len(raw) <= width:
            out.append(raw)
        else:
            out.extend(textwrap.wrap(raw, max(width, 4), replace_whitespace=False, drop_whitespace=False,
                                     break_long_words=True) or [""])
    return out


def _line_width(frags: list[Frag]) -> int:
    return sum(cell_len(t) for _, t, _ in frags)


def _framed(frags: list[Frag], inner: int, border: Style, fill: Style) -> list[Frag]:
    pad = max(inner - _line_width(frags), 0)
    out: list[Frag] = [(border, "│ ", None)]
    out += [(s if s is not None else fill, t, tg) for s, t, tg in frags]
    out.append((fill, " " * pad, None))
    out.append((border, " │", None))
    return out


def _top(width: int, border: Style, label: Style, title: str = "") -> list[Frag]:
    if title:
        t = f" {title} "
        return [(border, "╭─", None), (label, t, None), (border, "─" * max(width - 3 - cell_len(t), 0) + "╮", None)]
    return [(border, "╭" + "─" * (width - 2) + "╮", None)]


def _bottom(width: int, border: Style) -> list[Frag]:
    return [(border, "╰" + "─" * (width - 2) + "╯", None)]


def user_box_lines(text: str, width: int) -> list[list[Frag]]:
    """The dark-blue box around what the user typed."""
    width = max(width, 20)
    inner = width - 4
    body = _wrap(text.strip() or " ", inner)
    if len(body) > MAX_USER_ROWS:
        extra = len(body) - MAX_USER_ROWS + 1
        body = body[:MAX_USER_ROWS - 1] + [f"… +{extra} more lines"]
    lines = [_top(width, S_UB, S_UL, "you")]
    for ln in body:
        lines.append(_framed([(S_UT, ln, None)], inner, S_UB, S_UT))
    lines.append(_bottom(width, S_UB))
    return lines


@lru_cache(maxsize=1)
def _md_console() -> Console:
    return Console(file=io.StringIO(), width=100, highlight=False, force_terminal=False, color_system=None)


def markdown_lines(text: str, width: int) -> list[list[tuple[Style, str]]]:
    """Render `text` as Markdown into styled lines of at most `width` columns (no padding)."""
    con = _md_console()
    renderable = Markdown(text, code_theme="monokai") if len(text) < 3000 else Text(text)
    rows = con.render_lines(renderable, con.options.update(width=max(width, 8)), pad=False)
    out: list[list[tuple[Style, str]]] = []
    for row in rows:
        out.append([((seg.style or S_NONE) + S_MSG if not (seg.style and seg.style.color) else seg.style, seg.text)
                    for seg in row if seg.text and not seg.control])
    while out and not out[-1]:
        out.pop()
    return out or [[(S_MSG, "")]]


def _preview(box: Box) -> str:
    """Prose of the reply that is still streaming in (tool blocks and <think> text removed)."""
    _think, content = split_think(box.stream)
    return strip_tool_blocks(content).strip()


def _live_status(box: Box) -> str:
    """One dim line under a collapsed, working box: what is happening right now."""
    from .animations import StreamView
    running = next((e for e in reversed(box.entries) if e.kind == "tool" and e.t1 is None), None)
    if running is not None:
        last = next((l for l in reversed(running.body) if l.strip()), "")
        return f"{running.title} {running.detail}".strip() + (f"  │ {last.strip()}" if last else "")
    _think, content = split_think(box.stream)
    return StreamView.status_for(content) if content.strip() else ""


# ---------------------------------------------------------------- layout
@dataclass
class Layout:
    lines: list[list[Frag]]
    hits: list[tuple[int, Target]]      # (row, target) of every selectable header, top to bottom


def layout(boxes: list[Box], width: int, now: float, *, selected: Target | None = None, first_title: bool = True,
           body_rows: int = ENTRY_BODY_ROWS, max_rows: int | None = None, start: int = 0) -> Layout:
    """Lay the agent's boxes out for `width` columns. `start` is the index of the first box (for targets)."""
    width = max(width, 24)
    inner = width - 4
    lines: list[list[Frag]] = []
    hits: list[tuple[int, Target]] = []

    def add(frags: list[Frag]):
        lines.append(_framed(frags, inner, S_AB, S_NONE))

    for k, box in enumerate(boxes):
        bi = start + k
        title = "codedroid" if (first_title and k == 0 and start == 0) else ""
        lines.append(_top(width, S_AB, S_AL, title))
        if box.has_header:
            tgt = ("box", bi)
            sel = selected == tgt
            marker = "▼ " if box.open else "▶ "
            style = S_SEL if sel else STATE_STYLE.get(box.state, S_HEAD)
            hits.append((len(lines), tgt))
            add([(style, marker + _fit(header_text(box, now), inner - 2), tgt)])
            if not box.open:
                for e in box.entries:                    # retries and warnings stay visible while collapsed
                    if e.kind in ("notice", "error") and not (box.state == "working" and e.detail == box.status):
                        add([(S_BAD if e.kind == "error" else S_WARN, "  ⚠ " + _fit(e.detail, inner - 5), tgt)])
                if box.status and box.state == "working":
                    add([(S_WARN, "  ⚠ " + _fit(box.status, inner - 5), tgt)])
                if box.state == "working":
                    live = _live_status(box)
                    if live:
                        add([(S_DIM, "  " + _fit(live, inner - 4), tgt)])
            if box.open:
                entries = list(box.entries)
                if box.state == "working" and not any(e.running for e in entries):
                    entries.append(Entry("thinking", "Thinking...", t0=now))     # between two tool calls
                for j, e in enumerate(entries):
                    et = ("entry", bi, j) if j < len(box.entries) else None
                    _entry_lines(e, et, selected, inner, now, body_rows, add, hits, lines)
                if box.message:
                    add([])                                # a blank row between the details and the message
        if box.message:
            for row in markdown_lines(box.message, inner):
                add([(s, t, None) for s, t in row])
        elif box.state == "working" and not box.open:
            live = _preview(box)
            if live:
                for row in markdown_lines(live[-1200:], inner)[-8:]:
                    add([(S_BODY if s == S_MSG else s, t, None) for s, t in row])
        if box.alert:
            st = STATE_STYLE.get(box.alert[0], S_WARN)
            for ln in _wrap(box.alert[1], inner - 2):
                add([(st, "  " + ln, None)])
        lines.append(_bottom(width, S_AB))

    if max_rows and len(lines) > max_rows:               # a single box taller than the screen: show its tail
        cut = len(lines) - (max_rows - 1)
        lines = [[(S_DIM, _fit(f"⋮ {cut} lines above (/expand prints everything)", width), None)]] + lines[cut:]
        hits = [(r - cut + 1, t) for r, t in hits if r - cut + 1 >= 1]
    return Layout(lines, hits)


def _entry_lines(e: Entry, tgt, selected, inner, now, body_rows, add, hits, lines):
    sel = tgt is not None and selected == tgt
    open_ = e.open
    marker = ("▼ " if open_ else "▶ ")
    label = entry_label(e)
    if e.kind in ("notice", "error"):
        st = S_BAD if e.kind == "error" else S_WARN
        for n, ln in enumerate(_wrap(e.detail or e.title, inner - 5)):
            add([(S_NONE, "   ", None), (st, ("⚠ " if e.kind == "notice" else "✗ ") + ln if n == 0 else "  " + ln, None)])
        return
    style = S_SEL if sel else (S_BAD if (e.kind == "tool" and e.ok is False) else S_ENTRY)
    meta = "" if e.kind == "plan" else " ▪ " + fmt_short(e.seconds(now))
    detail = ("  " + e.detail) if e.detail else ""
    room = inner - 3 - cell_len(marker) - cell_len(label) - cell_len(meta)
    detail = _fit(detail, max(room, 0)) if room > 4 else ""
    row = len(lines)
    if tgt is not None:
        hits.append((row, tgt))
    frags: list[Frag] = [(S_NONE, "   ", tgt), (style, marker + label, tgt)]
    if detail:
        frags.append((S_SEL if sel else S_BODY, detail, tgt))
    if meta:
        frags.append((S_SEL if sel else S_META, meta, tgt))
    add(frags)
    if open_:
        body = e.body
        if e.kind == "thinking":
            body = []
        wrapped: list[str] = []
        for raw in body:
            wrapped.extend(_wrap(raw, inner - 8))
        shown = wrapped[-body_rows:] if len(wrapped) > body_rows else wrapped
        if len(wrapped) > len(shown):
            add([(S_NONE, "     ", tgt), (S_DIM, f"⋮ {len(wrapped) - len(shown)} earlier lines", tgt)])
        for ln in shown:
            add([(S_NONE, "     ", tgt), (S_GUT, "│ ", tgt), (S_BODY, ln, tgt)])


# ---------------------------------------------------------------- converters
def to_rich(lines: list[list[Frag]]) -> Text:
    out = Text(no_wrap=True, overflow="crop")
    for n, frags in enumerate(lines):
        for style, text, _ in frags:
            if text:
                out.append(text, style=style)
        if n < len(lines) - 1:
            out.append("\n")
    return out


@lru_cache(maxsize=512)
def pt_style(style: Style) -> str:
    parts: list[str] = []
    if style.color and style.color.type != ColorType.DEFAULT:
        parts.append("fg:" + style.color.get_truecolor().hex)
    if style.bgcolor and style.bgcolor.type != ColorType.DEFAULT:
        parts.append("bg:" + style.bgcolor.get_truecolor().hex)
    for attr, word in (("bold", "bold"), ("italic", "italic"), ("underline", "underline"), ("strike", "strike"),
                       ("reverse", "reverse")):
        if getattr(style, attr):
            parts.append(word)
    return " ".join(parts)


def to_pt(lines: list[list[Frag]], handler_for=None) -> list[tuple]:
    """prompt_toolkit fragments; `handler_for(target)` returns a mouse handler or None."""
    out: list[tuple] = []
    for n, frags in enumerate(lines):
        for style, text, tgt in frags:
            if not text:
                continue
            handler = handler_for(tgt) if (handler_for and tgt is not None) else None
            st = pt_style(style)
            out.append((st, text, handler) if handler else (st, text))
        if n < len(lines) - 1:
            out.append(("", "\n"))
    return out


def print_static(console: Console, boxes: list[Box], now: float, *, start: int = 0, first_title: bool = True,
                 expand: bool = False) -> None:
    """Print boxes into the scrollback (as they are now: tapped-open boxes stay open). `expand` opens everything."""
    if not boxes:
        return
    if expand:
        import copy
        boxes = copy.deepcopy(boxes)
        for b in boxes:
            b.open = True
            for e in b.entries:
                e.open = True
    lay = layout(boxes, console.width, now, first_title=first_title, body_rows=10 ** 6 if expand else ENTRY_BODY_ROWS,
                 start=start)
    console.print(to_rich(lay.lines), soft_wrap=True)


def print_user_box(console: Console, text: str) -> None:
    console.print(to_rich(user_box_lines(text, console.width)), soft_wrap=True)
