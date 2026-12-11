"""Layout of the banner, the 2x2 menu grid and the boxed lists, plus the real keyboard-driven widgets."""
import io

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.cells import cell_len
from rich.console import Console

from interface.theme import BANNER, BANNER_BIG, RICH_THEME, banner_art
from interface.ui import UI, grid_lines, justify, list_lines, rich_text
from rich.text import Text


def widths(lines):
    return {sum(cell_len(t) for _, t, _ in segs) for segs in lines}


@pytest.mark.parametrize("w", [24, 30, 45, 80, 140])
@pytest.mark.parametrize("cell_h", [1, 3])
def test_grid_is_always_exactly_the_requested_width(w, cell_h):
    lines = grid_lines(["Chat", "Projects", "Settings", "Exit"], w, 2, cols=2, cell_h=cell_h, title="MENU")
    assert widths(lines) == {w}
    assert len(lines) == 3 + 2 * cell_h + 0 or len(lines) == 2 + 2 * cell_h + 1
    text = rich_text(lines).plain
    assert "[1] Chat" in text and "[4] Exit" in text and text.startswith("┌─ MENU")


def test_grid_marks_only_the_active_cell_and_odd_counts_work():
    lines = grid_lines(["A", "B", "C"], 40, 1)
    kinds = [(k, i) for segs in lines for k, _, i in segs if k == "a"]
    assert kinds == [("a", 1)]
    assert widths(lines) == {40}


@pytest.mark.parametrize("w", [24, 45, 100])
def test_list_box_rows_never_overflow_the_width(w):
    labels = ["＋ New chat", "A very long conversation title that cannot possibly fit on a phone screen", "x"]
    hints = ["", "12 msgs · 2026-12-11 11:00", "hint"]
    for sel in (0, 1, 2):
        lines = list_lines("Chats", labels, hints, None, sel, 0, 5, w, "↑/↓ move · Enter select")
        assert widths(lines) == {w}
    assert "▸" in rich_text(list_lines("T", labels, hints, None, 1, 0, 5, w)).plain


def test_list_box_shows_more_markers_when_paged():
    lines = list_lines("T", [str(i) for i in range(30)], [""] * 30, None, 15, 10, 5, 40)
    plain = rich_text(lines).plain
    assert "↑ more" in plain and "↓ more" in plain


def test_banner_picks_the_biggest_art_that_fits():
    assert banner_art(100, 40)[0] == BANNER_BIG
    assert banner_art(45, 40)[0] == BANNER                      # narrow phone: 3-row art
    assert banner_art(100, 20)[0] == BANNER                     # short terminal: 3-row art
    assert banner_art(20, 40)[0] == ["CODEDROID"]
    assert {len(l) for l in BANNER_BIG} == {53}


def test_banner_is_full_width_and_monochrome():
    c = Console(file=io.StringIO(), width=90, height=40, theme=RICH_THEME, force_terminal=True, color_system="truecolor")
    UI(c, interactive=False).begin_screen("x", ["Home"], banner=True, menu=("MENU", ["Chat", "Projects", "Settings", "Exit"], 0))
    out = c.file.getvalue()
    plain = Console(file=io.StringIO(), width=90, height=40, theme=RICH_THEME)
    UI(plain, interactive=False).begin_screen("x", ["Home"], banner=True)
    first = plain.file.getvalue().splitlines()[0]
    assert len(first) == 90 and first.startswith("┌") and first.endswith("┐")
    assert "█" in plain.file.getvalue()
    import re
    colours = set(re.findall(r"\x1b\[[0-9;]*m", out))
    assert not any(code for code in colours if ";255;0;" in code or "38;2;0;240;255" in code)   # no old cyan/magenta


def test_justify_drops_right_part_when_it_does_not_fit():
    assert justify(Text("left"), Text("right"), 20).plain == "left" + " " * 11 + "right"
    assert justify(Text("a long left side"), Text("right"), 18).plain == "a long left side"


def run_keys(feed, fn):
    with create_pipe_input() as inp:
        with create_app_session(input=inp, output=DummyOutput()):
            inp.send_text(feed)
            return fn()


def make_ui():
    return UI(Console(file=io.StringIO(), width=80, height=40, theme=RICH_THEME), interactive=True)


GRID = [("Chat", ""), ("Projects", ""), ("Settings", ""), ("Exit", "")]


def test_grid_keyboard_navigation():
    ui = make_ui()
    assert run_keys("\r", lambda: ui.grid_select("MENU", GRID)) == 0
    assert run_keys("\x1b[C\r", lambda: ui.grid_select("MENU", GRID)) == 1          # right
    assert run_keys("\x1b[B\r", lambda: ui.grid_select("MENU", GRID)) == 2          # down
    assert run_keys("\x1b[B\x1b[C\r", lambda: ui.grid_select("MENU", GRID)) == 3
    assert run_keys("\x1b[D\r", lambda: ui.grid_select("MENU", GRID)) == 3          # left wraps
    assert run_keys("3", lambda: ui.grid_select("MENU", GRID)) == 2                 # number jumps
    assert run_keys("q", lambda: ui.grid_select("MENU", GRID, cancel_value=3)) == 3


def test_list_select_keyboard_and_cancel():
    ui = make_ui()
    opts = [("＋ New chat", ""), ("one", "1 msg"), ("two", "2 msgs")]
    assert run_keys("\r", lambda: ui.select("Chats", opts)) == 0
    assert run_keys("\x1b[B\x1b[B\r", lambda: ui.select("Chats", opts)) == 2
    assert run_keys("2", lambda: ui.select("Chats", opts)) == 1
    assert run_keys("q", lambda: ui.select("Chats", opts, cancel_value=None)) is None
