"""Layout of the banner, the 2x2 menu grid and the boxed lists, plus the real keyboard-driven widgets."""
import io

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.cells import cell_len
from rich.console import Console

from interface.theme import BANNER, BANNER_BIG, RICH_THEME, banner_art
from interface.ui import UI, grid_lines, justify, menu_lines, rich_text, wrap_label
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
@pytest.mark.parametrize("tall", [True, False])
def test_button_grid_rows_never_overflow_the_width(w, tall):
    labels = ["＋ New chat", "A very long conversation title that cannot possibly fit on a phone screen", "x", "y"]
    hints = ["", "12 msgs · 2026-12-11 11:00", "hint", ""]
    for sel in (0, 1, 3):
        for buttons in (None, [("back", "← Back"), ("home", "⌂ Home")]):
            lines = menu_lines("Chats", labels, hints, None, sel, w, tall=tall, footer="↑/↓ move", buttons=buttons)
            assert widths(lines) == {w}


def test_button_grid_is_three_wide_with_no_numbers_and_marks_one_selection():
    labels = [f"Item {i}" for i in range(7)]
    lines = menu_lines("T", labels, [""] * 7, None, 4, 90)
    plain = rich_text(lines).plain
    assert plain.splitlines()[0].count("┬") == 2                       # three columns
    assert all(f"Item {i}" in plain for i in range(7))
    assert "[1]" not in plain and "1 Item" not in plain                 # no numeric buttons
    assert [i for segs in lines for k, _, i in segs if k == "a"] and \
        {i for segs in lines for k, _, i in segs if k == "a"} == {4}


def test_button_grid_shows_hints_under_the_label_and_wraps_long_labels():
    plain = rich_text(menu_lines("T", ["Remove from list", "Go"], ["files stay on disk", ""], None, 0, 50)).plain
    rows = plain.splitlines()
    label_row = next(i for i, r in enumerate(rows) if "Remove from list" in r)
    assert "files stay on disk" in rows[label_row + 1]
    assert wrap_label("auto-approve this session", 14, 3) == ["auto-approve", "this session"]
    assert wrap_label("one two three four five six", 9, 2)[-1].endswith("…")
    assert wrap_label("supercalifragilistic", 8, 3) == ["supercal", "ifragili", "stic"]


def test_button_grid_with_fewer_than_three_options_fills_the_width():
    lines = menu_lines("Exit?", ["Yes", "No"], ["", ""], None, 1, 60, footer="move")
    assert rich_text(lines).plain.splitlines()[0].count("┬") == 1 and widths(lines) == {60}


def test_scrolled_grid_draws_only_the_requested_rows():
    labels = [f"Item {i}" for i in range(12)]
    plain = rich_text(menu_lines("T", labels, [""] * 12, None, 7, 90, rows=(1, 3))).plain
    assert "Item 3" in plain and "Item 8" in plain and "Item 0" not in plain and "Item 9" not in plain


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


def test_button_menu_keyboard_navigation_and_cancel():
    ui = make_ui()
    opts = [(f"item {i}", "") for i in range(8)]                        # 3 + 3 + 2 buttons
    assert run_keys("\r", lambda: ui.select("Menu", opts)) == 0
    assert run_keys("\x1b[C\r", lambda: ui.select("Menu", opts)) == 1       # right
    assert run_keys("\x1b[B\r", lambda: ui.select("Menu", opts)) == 3       # down = next row
    assert run_keys("\x1b[B\x1b[B\r", lambda: ui.select("Menu", opts)) == 6
    assert run_keys("\x1b[B\x1b[B\x1b[B\r", lambda: ui.select("Menu", opts)) == 0   # wraps to the top
    assert run_keys("\x1b[A\r", lambda: ui.select("Menu", opts)) == 6       # up from the top wraps down
    assert run_keys("\x1b[D\r", lambda: ui.select("Menu", opts)) == 7       # left wraps
    assert run_keys("\x1b[F\r", lambda: ui.select("Menu", opts)) == 7       # End
    assert run_keys("2\r", lambda: ui.select("Menu", opts)) == 0             # number keys are not shortcuts
    assert run_keys("q", lambda: ui.select("Menu", opts, cancel_value=None)) is None


def test_long_menus_scroll_to_keep_the_selection_visible():
    ui = make_ui()
    ui.console = Console(file=io.StringIO(), width=80, height=18, theme=RICH_THEME)
    opts = [(f"item {i}", "") for i in range(60)]
    assert run_keys("\x1b[B" * 12 + "\r", lambda: ui.select("Menu", opts)) == 36
    assert run_keys("\x1b[F\r", lambda: ui.select("Menu", opts)) == 59


# ----------------------------------------------------------------- touch: Back / Home / Cancel buttons
from interface.blocks import Block, block_lines, blocks_rich, toggle_all  # noqa: E402
from interface.ui import GoHome  # noqa: E402


def click(x, y):
    """SGR mouse press + release at 0-based (x, y)."""
    return f"\x1b[<0;{x + 1};{y + 1}M\x1b[<0;{x + 1};{y + 1}m"


def row_of(lines, key):
    for r, segs in enumerate(lines):
        if any(i == key for _, _, i in segs):
            return r, next(sum(cell_len(t) for _, t, _ in segs[:k]) + 1 for k, (_, _, i) in enumerate(segs) if i == key)
    raise AssertionError(key)


def test_button_grid_has_a_touch_button_row_of_exact_width():
    lines = menu_lines("T", ["a", "b"], ["", ""], None, 0, 40, buttons=[("back", "← Back"), ("home", "⌂ Home")])
    assert widths(lines) == {40}
    plain = rich_text(lines).plain
    assert "← Back" in plain and "⌂ Home" in plain and "┬" in plain and plain.rstrip().endswith("┘")
    assert plain.count("← Back") == 1                                   # one Back button, not two


def test_back_button_tap_returns_cancel_value_and_home_raises():
    ui = make_ui()
    opts = [("one", ""), ("two", "")]
    ui.mouse, ui.can_home = True, True
    lines = menu_lines("T", ["one", "two"], ["", ""], None, 0, ui.width,
                       buttons=[("back", "← Back"), ("home", "⌂ Home")])
    y, x = row_of(lines, "back")
    assert run_keys(click(x + 2, y), lambda: ui.select("T", opts, cancel_value="CANCELLED")) == "CANCELLED"
    y, x = row_of(lines, "home")
    with pytest.raises(GoHome):
        run_keys(click(x + 2, y), lambda: ui.select("T", opts))
    y, x = row_of(lines, 1)                                            # tapping a row selects it
    assert run_keys(click(x + 3, y), lambda: ui.select("T", opts)) == 1


def test_no_home_button_outside_sections_and_none_when_touch_is_off():
    ui = make_ui()
    ui.mouse, ui.can_home = True, False
    seen = {}
    orig = ui._pt_fragments
    ui._pt_fragments = lambda lines: seen.setdefault("text", " ".join(t for l in lines for _, t, _ in l)) and orig(lines)
    run_keys("\r", lambda: ui.select("T", ["a"]))
    assert "Back" in seen["text"] and "Home" not in seen["text"]
    ui.mouse = False
    seen.clear()
    run_keys("\r", lambda: ui.select("T", ["a"]))
    assert "Back" not in seen["text"]


def test_backspace_and_esc_go_back_but_arrows_move_between_buttons():
    ui = make_ui()
    assert run_keys("\x7f", lambda: ui.select("T", ["a", "b"], cancel_value=None)) is None
    assert run_keys("\x1b", lambda: ui.select("T", ["a", "b"], cancel_value=None)) is None
    assert run_keys("\x1b[C\r", lambda: ui.select("T", ["a", "b"], cancel_value=None)) == 1


def test_tapping_a_grid_cell_selects_it():
    ui = make_ui()
    # tall cells (cell_h=3): rows 1-3 first row of cells, 5-7 second; second column starts past the middle
    assert run_keys(click(60, 6), lambda: ui.grid_select("MENU", GRID)) == 3
    assert run_keys(click(10, 2), lambda: ui.grid_select("MENU", GRID)) == 0


def test_ask_can_be_cancelled_with_esc_and_the_cancel_button():
    ui = make_ui()
    assert run_keys("hello\r", lambda: ui.ask("Name")) == "hello"
    assert run_keys("\x1b", lambda: ui.ask("Name")) is None
    assert run_keys("\x03", lambda: ui.ask("Name")) is None


# ----------------------------------------------------------------- collapsible blocks
def test_block_layout_collapsed_and_expanded():
    b = [Block("Thinking", ["line one", "line two"], "2 lines", kind="thinking"),
         Block("run_command  $ ls", ["a", "b", "c"], "exit 0 · 3 lines", "ok", "command", open=True)]
    lines, rows = block_lines(b, 50)
    plain = blocks_rich(lines).plain.splitlines()
    assert plain[0].startswith("▶ Thinking") and plain[0].rstrip().endswith("2 lines")
    assert plain[1].startswith("▼ ✓ run_command") and plain[2].startswith("  │ a")
    assert rows == [0, 1] and len(plain) == 5 and all(len(l) <= 50 for l in plain)
    assert toggle_all(b) is True and all(x.open for x in b)
    assert toggle_all(b) is False and not any(x.open for x in b)


def test_long_blocks_are_wrapped_and_capped():
    b = [Block("t", ["word " * 60] + [f"l{i}" for i in range(80)], open=True)]
    lines, _ = block_lines(b, 40, max_body=10)
    plain = blocks_rich(lines).plain.splitlines()
    assert len(plain) == 1 + 10 + 1 and "more lines" in plain[-1] and all(len(l) <= 40 for l in plain)


def test_viewer_toggles_with_keys():
    ui = make_ui()
    blocks = [Block("A", ["x"]), Block("B", ["y"])]
    run_keys("\r\x1b[B\rq", lambda: ui.blocks_viewer("Help", blocks))       # Enter, down, Enter, quit
    assert [b.open for b in blocks] == [True, True]
    blocks = [Block("A", ["x"]), Block("B", ["y"])]
    run_keys("\r\r\x1b[Bq", lambda: ui.blocks_viewer("Help", blocks))       # open then close A
    assert [b.open for b in blocks] == [False, False]
    blocks = [Block("A", ["x"]), Block("B", ["y"])]
    run_keys("aq", lambda: ui.blocks_viewer("Help", blocks))                  # 'a' opens everything
    assert all(b.open for b in blocks)


def test_viewer_header_tap_toggles_a_block():
    ui = make_ui()
    blocks = [Block("A", ["x"]), Block("B", ["y"])]
    # rows: 0 title, 1 rule, 2 header A, 3 header B -> tap header B, then quit
    run_keys(click(5, 3) + "q", lambda: ui.blocks_viewer("Help", blocks))
    assert [b.open for b in blocks] == [False, True]


def test_add_block_prints_expanded_without_a_prompt_and_queues_with_one():
    ui = UI(Console(file=io.StringIO(), width=60, height=30, theme=RICH_THEME), interactive=False)
    ui.add_block(Block("Thinking", ["secret thought"], "1 line"))
    assert "▼ Thinking" in ui.console.file.getvalue() and "secret thought" in ui.console.file.getvalue()
    ui.interactive, ui.defer_blocks = True, True
    ui.add_block(Block("Thinking", ["queued"]))
    assert len(ui.pending_blocks) == 1 and not ui.pending_blocks[0].open
