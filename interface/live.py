"""The live part of a chat turn.

While the agent works, a worker thread runs it and this module draws the turn's boxes in the main thread
(a small prompt_toolkit app at the bottom of the screen). You can tap or arrow to a header and open it while
the agent is still going, and Ctrl+C cancels.

Anything that needs the normal terminal (an approval dialog, moving finished boxes up into the scrollback)
briefly ends the live view, does its thing, and starts it again.
"""
from __future__ import annotations

import os
import threading
import time

from rich.console import Console

from .turn import Turn, layout, print_static, to_pt
from .theme import PT_STYLE

HINT = " tap a ▶ to open it · Ctrl+C cancels"
HINT_KEYS = " ↑/↓ select · Enter open/close · a all · Ctrl+C cancels"


class _Request:
    """Something the worker needs the main thread to do (e.g. show an approval dialog) and wait for."""

    def __init__(self, fn):
        self.fn = fn
        self.done = threading.Event()
        self.result = None
        self.error: BaseException | None = None


class LiveRun:
    def __init__(self, ui, turn: Turn, console: Console | None = None, clock=time.monotonic):
        self.ui = ui
        self.turn = turn
        self.console = console or ui.console
        self.clock = clock
        self.lock = threading.RLock()
        self.requests: list[_Request] = []
        self.finished = threading.Event()
        self.result = None
        self.error: BaseException | None = None
        self.app = None
        self.selected = None
        self.hits: list = []
        self.cancel_cb = None               # set by the runner: asks the agent to stop
        self.cancelling = False
        self.detached = False               # the user gave up waiting: ignore anything the worker still says
        self.commit_pending = False

    # ------------------------------------------------------------ called from the worker thread
    def on_event(self, kind: str, payload: dict) -> None:
        if self.detached:
            return
        with self.lock:
            self.turn.apply(kind, payload)
            if kind in ("assistant_done", "tool_result", "warning", "retry", "error") and self._overflow():
                self.commit_pending = True
        if self.commit_pending:
            self.wake()
        else:
            self.invalidate()

    def on_output(self, line: str) -> None:
        if self.detached:
            return
        with self.lock:
            self.turn.add_output(line)
        self.invalidate()

    def ask(self, fn):
        """Run `fn` in the main thread (with the live view paused) and return its result."""
        req = _Request(fn)
        with self.lock:
            self.requests.append(req)
        self.wake()
        while not req.done.wait(0.25):
            if self.detached:
                raise KeyboardInterrupt
        if req.error is not None:
            raise req.error
        return req.result

    # ------------------------------------------------------------ thread-safe nudges to the app
    def invalidate(self) -> None:
        app = self.app
        if app is not None:
            try:
                app.invalidate()
            except Exception:
                pass

    def wake(self) -> None:
        """End the live view so the main loop can service a request, a commit or the end of the run."""
        app = self.app
        loop = getattr(app, "loop", None) if app is not None else None
        if loop is None:
            return

        def _exit():
            try:
                app.exit(result="wake")
            except Exception:
                pass
        try:
            loop.call_soon_threadsafe(_exit)
        except Exception:
            pass

    # ------------------------------------------------------------ sizing / committing
    @staticmethod
    def max_rows() -> int:
        try:
            lines = os.get_terminal_size().lines
        except OSError:
            lines = 30
        return max(lines - 4, 8)

    def _live_boxes(self):
        return self.turn.boxes[self.turn.committed:]

    def _overflow(self) -> bool:
        boxes = self._live_boxes()
        if not boxes or not boxes[0].closed:
            return False
        lay = layout(boxes, max(self.console.width - 1, 24), self.clock(), start=self.turn.committed,
                     first_title=self.turn.committed == 0)
        return len(lay.lines) > self.max_rows()

    def _commit(self) -> None:
        """Move the oldest finished boxes up into the scrollback until what is left fits on screen."""
        with self.lock:
            self.commit_pending = False
            while self._live_boxes() and self._live_boxes()[0].closed and self._overflow():
                i = self.turn.committed
                print_static(self.console, [self.turn.boxes[i]], self.clock(), start=i, first_title=(i == 0))
                self.turn.committed += 1

    # ------------------------------------------------------------ the main-thread loop
    def run(self, work):
        """Run `work()` in a worker thread while drawing the turn. Returns work's result."""
        worker = threading.Thread(target=self._worker, args=(work,), daemon=True, name="agent")
        worker.start()
        try:
            while True:
                if self.commit_pending:
                    self._commit()
                self._service_requests()
                if self.detached or (self.finished.is_set() and not self.requests):
                    break
                self._run_app()
        finally:
            self.app = None
        if not self.detached:
            worker.join(timeout=5)
        if self.error is not None:
            raise self.error
        return self.result

    def _worker(self, work) -> None:
        try:
            self.result = work()
        except BaseException as e:                 # surfaced in the main thread by run()
            self.error = e
        finally:
            self.finished.set()
            self.wake()

    def _service_requests(self) -> None:
        while True:
            with self.lock:
                req = self.requests.pop(0) if self.requests else None
            if req is None:
                return
            try:
                req.result = req.fn()
            except BaseException as e:
                req.error = e
            req.done.set()

    # ------------------------------------------------------------ the live app
    def _fragments(self):
        from prompt_toolkit.application import get_app
        from prompt_toolkit.mouse_events import MouseEventType
        try:
            size = get_app().output.get_size()
            width, rows = size.columns, size.rows
        except Exception:
            width, rows = self.console.width, 30

        def handler_for(target):
            def handler(ev):
                if ev.event_type == MouseEventType.MOUSE_UP:
                    with self.lock:
                        self.selected = target
                        self.turn.toggle(target)
                    get_app().invalidate()
                    return None
                return NotImplemented
            return handler if self.ui.mouse else None

        if self.commit_pending or self.requests or self.finished.is_set():
            # a wake-up may have arrived before the app's loop existed: the redraw timer catches it here
            app = get_app()
            if getattr(app, "loop", None) is not None:
                app.loop.call_soon(self._safe_exit, app)
        with self.lock:
            lay = layout(self._live_boxes(), max(width - 1, 24), self.clock(), selected=self.selected,
                         start=self.turn.committed, first_title=self.turn.committed == 0,
                         max_rows=max(rows - 3, 6))
            self.hits = lay.hits
        frags = to_pt(lay.lines, handler_for)
        hint = HINT if self.ui.mouse else HINT_KEYS
        label = " cancelling… press Ctrl+C again to stop waiting" if self.cancelling else hint
        return frags + [("", "\n"), ("class:hint", label)]

    @staticmethod
    def _safe_exit(app) -> None:
        try:
            app.exit(result="wake")
        except Exception:
            pass

    def _move(self, delta: int) -> None:
        with self.lock:
            targets = [t for _, t in self.hits]
            if not targets:
                return
            try:
                i = targets.index(self.selected)
            except ValueError:
                i = -1 if delta > 0 else len(targets)
            self.selected = targets[max(0, min(len(targets) - 1, i + delta))]

    def _on_cancel(self, app) -> None:
        if self.cancelling:                         # second press: stop waiting for the worker
            self.detached = True
            with self.lock:
                self.turn.cancel_running()
            app.exit(result="detach")
            return
        self.cancelling = True
        if self.cancel_cb:
            self.cancel_cb()
        app.invalidate()

    def _run_app(self) -> None:
        from prompt_toolkit import Application
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Layout, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.styles import Style

        kb = KeyBindings()

        @kb.add("up")
        @kb.add("k")
        def _(e):
            self._move(-1)

        @kb.add("down")
        @kb.add("j")
        def _(e):
            self._move(1)

        @kb.add("enter")
        @kb.add("space")
        @kb.add("right")
        @kb.add("left")
        def _(e):
            with self.lock:
                self.turn.toggle(self.selected)

        @kb.add("a")
        @kb.add("f6")
        def _(e):
            with self.lock:
                self.turn.toggle_all()

        @kb.add("c-c")
        def _(e):
            self._on_cancel(e.app)

        @kb.add("c-d")
        def _(e):
            pass

        window = Window(FormattedTextControl(self._fragments, focusable=True), wrap_lines=False,
                        always_hide_cursor=True, dont_extend_height=True)
        app = Application(layout=Layout(window), key_bindings=kb, full_screen=False, erase_when_done=True,
                          mouse_support=self.ui.mouse, refresh_interval=0.5, min_redraw_interval=0.05,
                          style=Style.from_dict(PT_STYLE))
        self.app = app

        def pre_run():                              # something may have happened since the loop last looked
            if self.commit_pending or self.requests or self.finished.is_set():
                app.exit(result="wake")

        try:
            app.run(pre_run=pre_run)
        except (KeyboardInterrupt, EOFError):          # a Ctrl+C that reached us as a signal: same as the key
            if not self.cancelling:
                self.cancelling = True
                if self.cancel_cb:
                    self.cancel_cb()
        finally:
            self.app = None
