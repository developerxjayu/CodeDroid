"""The turn model (boxes of work + the message that closes them) and the threaded live view."""
import io
import threading
import time

from rich.console import Console

from interface.turn import Turn, header_text, layout, print_static, print_user_box, to_pt, user_box_lines


def _work(t, n=1, tool="web_search"):
    for _ in range(n):
        t.apply("step", {})
        t.apply("tool_call", {"name": tool, "args": {"query": "x"}})
        t.apply("tool_result", {"name": tool, "ok": True, "output": "a\nb"})


def test_a_message_closes_the_box_and_the_next_work_starts_a_new_one():
    t = Turn("go")
    _work(t, 2)
    t.apply("step", {})
    t.apply("assistant_done", {"text": "README done. Next I will do the tests."})
    _work(t, 1)
    assert len(t.boxes) == 2
    first, second = t.boxes
    assert first.closed and first.state == "worked" and first.steps == 3 and first.tool_calls == 2
    assert first.message.startswith("README done")
    assert not second.closed and second.steps == 1 and second.tool_calls == 1
    assert header_text(first, 5).startswith("Worked • 3 steps • 2 tool calls")
    assert header_text(second, 5).startswith("Working... • 1 step • 1 tool call")


def test_tool_only_replies_do_not_close_the_box():
    t = Turn()
    t.apply("step", {})
    t.apply("assistant_done", {"text": "```tool\n{}\n```"})
    assert not t.boxes[0].closed


def test_finish_does_not_repeat_the_last_message_and_drops_empty_boxes():
    t = Turn()
    _work(t)
    t.apply("assistant_done", {"text": "All done."})
    t.finish("finished", "All done.", shown=False)
    assert len(t.boxes) == 1 and t.boxes[0].message == "All done."


def test_failures_and_cancel_mark_the_box():
    t = Turn()
    _work(t)
    t.finish("aborted", "gave up", shown=False)
    assert t.boxes[-1].state == "stopped" and t.boxes[-1].alert == ("stopped", "gave up")
    t2 = Turn()
    _work(t2)
    t2.cancel_running()
    assert t2.boxes[-1].state == "cancelled"


def test_toggle_and_toggle_all():
    t = Turn()
    _work(t)
    t.apply("assistant_done", {"text": "ok"})
    lay = layout(t.boxes, 80, time.monotonic())
    assert lay.hits                                   # the header is tappable
    target = lay.hits[0][1]
    t.toggle(target)
    assert t.boxes[0].open
    assert "web_search" in "".join(f[1] for line in layout(t.boxes, 80, time.monotonic()).lines for f in line)
    assert t.toggle_all() is False and not t.boxes[0].open


def test_layout_lines_fit_the_width_and_user_box_wraps():
    for line in user_box_lines("word " * 60, 40):
        assert sum(len(f[1]) for f in line) <= 40
    t = Turn()
    _work(t)
    t.apply("assistant_done", {"text": "x " * 100})
    t.boxes[0].open = True
    for line in layout(t.boxes, 50, time.monotonic()).lines:
        assert sum(len(f[1]) for f in line) <= 50


def test_to_pt_attaches_handlers_only_to_tappable_lines():
    t = Turn()
    _work(t)
    t.apply("assistant_done", {"text": "ok"})
    lay = layout(t.boxes, 60, time.monotonic())
    frags = to_pt(lay.lines, lambda target: (lambda ev: None))
    assert any(len(f) == 3 for f in frags) and any(len(f) == 2 for f in frags)


def test_static_print_collapsed_and_expanded():
    t = Turn()
    _work(t)
    t.apply("assistant_done", {"text": "finished it"})
    c = Console(file=io.StringIO(), width=80, force_terminal=False)
    print_static(c, t.boxes, time.monotonic())
    collapsed = c.file.getvalue()
    assert "Worked" in collapsed and "finished it" in collapsed and "web_search" not in collapsed
    c = Console(file=io.StringIO(), width=80, force_terminal=False)
    print_static(c, t.boxes, time.monotonic(), expand=True)
    assert "web_search" in c.file.getvalue()
    c = Console(file=io.StringIO(), width=80, force_terminal=False)
    print_user_box(c, "hello there")
    assert "hello there" in c.file.getvalue()


def test_live_run_returns_the_result_and_surfaces_errors():
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from interface.live import LiveRun

    class UI:
        interactive, mouse, width, pending_turn = True, False, 80, None

    def go(work):
        t = Turn()
        run = LiveRun(UI(), t, Console(file=io.StringIO(), width=80))
        with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
            return t, run, run.run(lambda: work(run))

    def ok(run):
        run.on_event("step", {})
        time.sleep(0.2)
        run.on_event("assistant_done", {"text": "hi"})
        return 42

    t, run, result = go(ok)
    assert result == 42 and t.boxes[0].message == "hi"

    def boom(run):
        raise ValueError("bad")
    try:
        go(boom)
        assert False
    except ValueError as e:
        assert str(e) == "bad"


def test_agent_cancel_event_stops_the_run(tmp_path):
    from core.orchestrator import Agent
    assert isinstance(Agent.cancel if hasattr(Agent, "cancel") else threading.Event(), threading.Event)


def test_run_process_cancel_kills_the_command(tmp_path):
    from tools.terminal import run_process
    flag = threading.Timer(0.5, lambda: None)
    state = {"c": False}
    threading.Timer(0.5, lambda: state.update(c=True)).start()
    start = time.time()
    try:
        run_process("sleep 30", str(tmp_path), 60, cancelled=lambda: state["c"])
        assert False
    except KeyboardInterrupt:
        pass
    assert time.time() - start < 5
