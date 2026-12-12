"""Tool framework: context, results, registry, approval and path safety."""
from __future__ import annotations

import difflib
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

MAX_OUTPUT = 12000  # characters of tool output handed back to the model


class ToolError(Exception):
    """Raised by a tool for an expected, reportable failure."""


@dataclass
class ToolResult:
    ok: bool
    output: str

    def render(self) -> str:
        return ("OK\n" if self.ok else "ERROR\n") + self.output


def truncate(text: str, limit: int = MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2:]
    return f"{head}\n... [truncated {len(text) - limit} chars] ...\n{tail}"


# approval(kind, summary, detail) -> bool. kind is "edit", "destructive" or "command".
ApprovalFn = Callable[[str, str, str], bool]


@dataclass
class ToolContext:
    root: Path
    approve: ApprovalFn
    backup_dir: Path
    settings: object | None = None          # config.Settings
    command_timeout: int = 120
    auto_approve: str = "off"               # off | edits | all
    env_keys: dict = field(default_factory=dict)
    search_fallback: str = "duckduckgo"
    http: object | None = None              # requests-like session for web tools
    on_output: Callable[[str], None] | None = None  # live command output
    cancelled: Callable[[], bool] | None = None     # True once the user cancelled the run (stops long commands)
    project_id: int | None = None           # for background-process bookkeeping
    log_dir: Path | None = None             # where background-process logs live

    def resolve(self, path: str) -> Path:
        """Resolve a path inside the project root; refuse escapes."""
        if not path:
            raise ToolError("Path is required.")
        p = Path(path).expanduser()
        full = (p if p.is_absolute() else self.root / p).resolve()
        root = self.root.resolve()
        if full != root and root not in full.parents:
            raise ToolError(f"Path '{path}' is outside the project directory ({root}).")
        return full

    def rel(self, full: Path) -> str:
        try:
            return str(full.resolve().relative_to(self.root.resolve())) or "."
        except ValueError:
            return str(full)

    def needs_approval(self, kind: str) -> bool:
        """destructive/command actions always ask unless auto_approve=all and kind != destructive."""
        if kind == "destructive":
            return True
        if self.auto_approve == "all":
            return False
        if kind == "edit":
            return self.auto_approve != "edits"
        return True

    def ask(self, kind: str, summary: str, detail: str = "") -> bool:
        if not self.needs_approval(kind):
            return True
        return bool(self.approve(kind, summary, detail))

    def backup(self, full: Path) -> Path | None:
        """Copy an existing file into the backup dir before changing it."""
        if not full.is_file():
            return None
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name = self.rel(full).replace("/", "__")
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        dest = self.backup_dir / f"{stamp}-{name}.bak"
        n = 1
        while dest.exists():
            dest = self.backup_dir / f"{stamp}-{n}-{name}.bak"
            n += 1
        shutil.copy2(full, dest)
        return dest


def make_diff(old: str, new: str, name: str, context: int = 3, max_lines: int = 200) -> str:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(),
                                      f"a/{name}", f"b/{name}", lineterm="", n=context))
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more diff lines)"]
    return "\n".join(lines)


@dataclass
class Tool:
    name: str
    description: str
    params: dict  # name -> "type: description"
    func: Callable[[ToolContext, dict], str]
    category: str = "general"

    def doc(self) -> str:
        args = ", ".join(f"{k} ({v})" for k, v in self.params.items()) or "no arguments"
        return f"- {self.name}: {self.description} Args: {args}"


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> str:
        return "\n".join(t.doc() for _, t in sorted(self._tools.items()))

    def execute(self, ctx: ToolContext, name: str, args: dict) -> ToolResult:
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(False, f"Unknown tool '{name}'. Available: {', '.join(self.names())}")
        if not isinstance(args, dict):
            return ToolResult(False, "Tool arguments must be a JSON object.")
        try:
            out = tool.func(ctx, args)
            return ToolResult(True, truncate(out if isinstance(out, str) else str(out)))
        except ToolError as e:
            return ToolResult(False, str(e))
        except KeyError as e:
            return ToolResult(False, f"Missing required argument: {e}")
        except Exception as e:  # tools must never crash the agent loop
            return ToolResult(False, f"{e.__class__.__name__}: {e}")


def default_registry() -> ToolRegistry:
    from . import filesystem, git, processes, project, terminal, testing, web
    reg = ToolRegistry()
    for mod in (filesystem, terminal, processes, git, testing, web, project):
        for t in mod.TOOLS:
            reg.register(t)
    return reg
