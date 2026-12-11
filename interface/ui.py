"""UI primitives: screens, arrow-key menus, prompts, panels, approval dialogs."""
from __future__ import annotations

import sys

from rich import box as rich_box
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from core.executor import strip_tool_blocks  # noqa: F401  (re-exported for the interface)

from .theme import BLUE, CYAN, DIM, GREEN, MAGENTA, PT_STYLE, RED, RICH_THEME, SECTIONS, YELLOW, gradient

Option = str | tuple  # label or (label, hint)


def is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


class UI:
    def __init__(self, console: Console | None = None, interactive: bool | None = None):
        self.console = console or Console(theme=RICH_THEME, highlight=False)
        self.interactive = is_interactive() if interactive is None else interactive
        self.eof = False        # stdin exhausted in plain mode, so loops can end
        self.dirty = False      # something worth reading is on screen (don't wipe it unseen)
        self._flash: list[tuple[str, str]] = []

    # ------------------------------------------------------------ output
    def print(self, *a, **kw):
        self.dirty = True
        self.console.print(*a, **kw)

    def rule(self, title: str = ""):
        self.console.print(Rule(Text(title, style=f"bold {CYAN}") if title else "", style=BLUE))

    def info(self, msg: str):
        self.dirty = True
        self.console.print(f"[cd.cyan]ℹ[/] {escape(msg)}")

    def ok(self, msg: str):
        self.dirty = True
        self.console.print(f"[cd.ok]✔[/] {escape(msg)}")

    def warn(self, msg: str):
        self.dirty = True
        self.console.print(f"[cd.warn]⚠[/] {escape(msg)}")

    def error(self, msg: str):
        self.dirty = True
        self.console.print(Panel(Text(msg), title="Error", title_align="left", border_style=RED, padding=(0, 1)))

    def flash(self, msg: str, kind: str = "ok"):
        """A one-line notice shown under the next screen header (survives the screen clear)."""
        self._flash.append((kind, msg))

    def panel(self, body, title: str = "", border: str = BLUE, **kw):
        self.dirty = True
        self.console.print(Panel(body, title=Text(f" {title} ", style=f"bold {CYAN}") if title else None,
                                 title_align="left", border_style=border, padding=(0, 1), **kw))

    def table(self, title: str, columns: list[str], rows: list[list], widths: list[int | None] | None = None):
        self.dirty = True
        t = Table(title=Text(title, style=f"bold {CYAN}"), border_style=BLUE, header_style=f"bold {MAGENTA}",
                  title_justify="left", expand=False)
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
    def begin_screen(self, section: str, crumbs: list[str], lines: list | None = None,
                     tagline: str | None = None) -> str:
        """Clear the screen and draw a framed header unique to `section`. Returns the accent colour.

        If something readable was printed since the last screen, wait for Enter first so it is not
        wiped before the user can read it.
        """
        spec = SECTIONS.get(section, SECTIONS["main"])
        accent = spec["accent"]
        if self.dirty and self.interactive:
            self.pause()
        self.dirty = False
        if self.console.is_terminal:
            self.console.clear()
        title = Text()
        title.append("◈ ", style=f"bold {accent}")
        for i, c in enumerate(crumbs):
            title.append(c, style=f"bold {accent}" if i == len(crumbs) - 1 else DIM)
            if i < len(crumbs) - 1:
                title.append(" ▸ ", style=DIM)
        body = [title] + list(lines or [])
        if tagline:
            body.insert(1, Text(tagline, style=DIM))
        self.console.print(Panel(Group(*body), box=getattr(rich_box, spec["box"]), border_style=accent,
                                 padding=(0, 1)))
        while self._flash:
            kind, msg = self._flash.pop(0)
            sym, color = {"ok": ("✔", GREEN), "warn": ("⚠", YELLOW), "error": ("✘", RED)}.get(kind, ("ℹ", CYAN))
            self.console.print(Text(f" {sym} {msg}", style=f"bold {color}"))
        return accent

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
        from prompt_toolkit.styles import Style
        try:
            val = prompt([("class:prompt", f"{message} "), ("class:hint", f"[{default}] " if default else ""),
                          ("class:prompt", "› ")], style=Style.from_dict(PT_STYLE), is_password=secret)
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
        idx = self.select(question, ["Yes", "No"], default=0 if default else 1, cancel_value=None)
        return idx == 0

    def select(self, title: str, options: list[Option], default: int = 0, cancel_value=None,
               footer: str = "↑/↓ move · Enter select · number jumps · Esc back",
               accent: str = CYAN, icons: list[str] | None = None):
        """Arrow-key menu. Returns the selected index, or cancel_value on Esc/q/Ctrl-C."""
        labels = [o[0] if isinstance(o, tuple) else o for o in options]
        hints = [o[1] if isinstance(o, tuple) and len(o) > 1 else "" for o in options]
        if not labels:
            return cancel_value
        if not self.interactive:
            return self._select_plain(title, labels, hints, default, cancel_value)
        return self._select_tui(title, labels, hints, default, cancel_value, footer, accent, icons)

    def _select_plain(self, title, labels, hints, default, cancel_value):
        self.console.print(Text(title, style=f"bold {CYAN}"))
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

    def _select_tui(self, title, labels, hints, default, cancel_value, footer, accent, icons):
        from prompt_toolkit import Application
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Layout, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.styles import Style

        n = len(labels)
        state = {"i": min(max(default, 0), n - 1)}
        rows = self.console.size.height
        page = max(4, min(n, rows - 10, 14))
        style = dict(PT_STYLE)
        style.update({"title": f"bold {accent}", "selected": f"bold {accent} reverse", "num": accent})

        def render():
            i = state["i"]
            start = max(0, min(i - page // 2, n - page))
            out = [("class:title", f" {title}\n")]
            if start > 0:
                out.append(("class:hint", "    ↑ more\n"))
            for k in range(start, min(start + page, n)):
                sel = k == i
                icon = f"{icons[k]} " if icons and k < len(icons) else ""
                num = f"{k + 1:>2}" if n <= 99 else "  "
                out.append(("class:selected" if sel else "class:num", f" {'▸' if sel else ' '} {num} "))
                out.append(("class:selected" if sel else "class:option", f"{icon}{labels[k]} "))
                if hints[k]:
                    out.append(("class:hint", f" {hints[k]}"))
                out.append(("", "\n"))
            if start + page < n:
                out.append(("class:hint", "    ↓ more\n"))
            out.append(("class:hint", f" {footer}"))
            return FormattedText(out)

        kb = KeyBindings()

        @kb.add("up")
        @kb.add("k")
        def _(e):
            state["i"] = (state["i"] - 1) % n

        @kb.add("down")
        @kb.add("j")
        def _(e):
            state["i"] = (state["i"] + 1) % n

        @kb.add("pageup")
        def _(e):
            state["i"] = max(0, state["i"] - page)

        @kb.add("pagedown")
        def _(e):
            state["i"] = min(n - 1, state["i"] + page)

        @kb.add("home")
        def _(e):
            state["i"] = 0

        @kb.add("end")
        def _(e):
            state["i"] = n - 1

        for d in "123456789":
            @kb.add(d)
            def _(e, d=d):
                if int(d) <= n:
                    state["i"] = int(d) - 1
                    e.app.exit(result=state["i"])

        @kb.add("0")
        def _(e):
            if n >= 10:
                state["i"] = 9
                e.app.exit(result=9)

        @kb.add("enter")
        def _(e):
            e.app.exit(result=state["i"])

        @kb.add("escape", eager=True)
        @kb.add("q")
        @kb.add("c-c")
        @kb.add("c-d")
        def _(e):
            e.app.exit(result=cancel_value)

        app = Application(layout=Layout(Window(FormattedTextControl(render), always_hide_cursor=True,
                                               height=page + 3 + (2 if n > page else 0))),
                          key_bindings=kb, style=Style.from_dict(style), full_screen=False,
                          erase_when_done=True, mouse_support=False)
        try:
            return app.run()
        except (EOFError, KeyboardInterrupt):
            return cancel_value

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

    # ------------------------------------------------------------ approvals
    def approve(self, kind: str, summary: str, detail: str = "", allow_session: bool = True) -> str:
        """Show an approval dialog. Returns 'yes', 'no' or 'session' (auto-approve edits)."""
        color = {"destructive": RED, "command": YELLOW, "edit": MAGENTA}.get(kind, MAGENTA)
        title = {"destructive": "⚠ DESTRUCTIVE ACTION", "command": "Run this command?",
                 "edit": "Change this file?"}.get(kind, "Approval")
        parts = [Text(summary, style="bold")]
        if detail:
            parts.append(Text(""))
            parts.append(Syntax(detail, "diff", theme="monokai", word_wrap=True)
                         if detail.lstrip().startswith(("---", "@@")) else Text(detail, style="#9fb4d9"))
        self.console.print(Panel(Group(*parts), title=Text(f" {title} ", style=f"bold {color}"),
                                 title_align="left", border_style=color, padding=(0, 1)))
        opts = ["Yes, do it", "No, skip"]
        if allow_session and kind == "edit":
            opts.append("Yes, and auto-approve file edits this session")
        idx = self.select("Approve?", opts, default=1, cancel_value=1, accent=color)
        return {0: "yes", 1: "no", 2: "session"}.get(idx, "no")
