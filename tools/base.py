"""Tool framework: context, results, registry, approval and path safety."""
from __future__ import annotations

import difflib
import hashlib
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .security import OMITTED, REDACTED, Redactor, is_env_file

MAX_OUTPUT = 12000  # characters of tool output handed back to the model


class ToolError(Exception):
    """Raised by a tool for an expected, reportable failure."""


@dataclass
class ToolResult:
    ok: bool
    output: str
    meta: dict | None = None        # facts for the agent (e.g. which lines of which file were read)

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
    last_meta: dict | None = None           # set by a tool to describe its result
    in_context: Callable[[dict], bool] | None = None   # "is this file section still visible to the model?"
    history: Callable[[], list[str]] | None = None     # earlier messages of this session, oldest first
    _redactor: Redactor | None = None

    def redact(self, text: str) -> str:
        if self._redactor is None:
            self._redactor = Redactor(self.root)
        return self._redactor(text)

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
        if kind in ("destructive", "secret"):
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
        self._prune_backups(keep=dest)
        return dest

    MAX_BACKUP_BYTES = 200_000_000

    def _prune_backups(self, keep: Path) -> None:
        """Drop the oldest file backups once they pass the size cap (deleted-folder copies are never touched)."""
        files = []
        for p in self.backup_dir.glob("*.bak"):
            try:
                st = p.stat()
            except OSError:
                continue
            files.append((p.name, st.st_size, p))            # names start with the time the copy was made
        total = sum(f[1] for f in files)
        for _, size, p in sorted(files):
            if total <= self.MAX_BACKUP_BYTES:
                break
            if p != keep:
                p.unlink(missing_ok=True)
                total -= size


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

    def schema(self) -> dict:
        """JSON Schema of the arguments, derived from the short 'type, optional' descriptions."""
        props, required = {}, []
        for name, spec in self.params.items():
            low = spec.lower()
            if low.startswith("int"):
                kind = "integer"
            elif low.startswith("bool"):
                kind = "boolean"
            elif low.startswith("seconds"):
                kind = "number"
            elif low.startswith("array"):
                kind = "array"
            else:
                kind = "string"
            props[name] = {"type": kind, "description": spec}
            if kind == "array":
                props[name]["items"] = {"type": "object"}
            if "optional" not in low and "default" not in low:
                required.append(name)
        return {"type": "object", "properties": props, "required": required}

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.schema()}


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self, hidden: set | frozenset = frozenset()) -> list[dict]:
        return [t.spec() for n, t in sorted(self._tools.items()) if n not in hidden]

    @staticmethod
    def _file_holds(ctx: ToolContext, path, marker: str) -> bool:
        """Source code that really contains the placeholder text (like CodeDroid's own) stays editable."""
        if not path:
            return False
        try:
            full = ctx.resolve(str(path))
            return not is_env_file(full) and marker.encode() in full.read_bytes()
        except (OSError, ToolError):
            return False

    @staticmethod
    def validate(tool: Tool, args: dict) -> dict:
        """Check required arguments and coerce the types models commonly get wrong ("5", "false")."""
        schema = tool.schema()
        out = dict(args)
        for name in schema["required"]:
            if out.get(name) is None:
                raise ToolError(f"Missing required argument: '{name}'")
        for name, prop in schema["properties"].items():
            value = out.get(name)
            if value is None:
                out.pop(name, None)
                continue
            kind = prop["type"]
            try:
                if kind == "integer":
                    out[name] = int(value)
                elif kind == "number":
                    out[name] = float(value)
                elif kind == "boolean" and not isinstance(value, bool):
                    if str(value).strip().lower() not in ("true", "false", "1", "0", "yes", "no"):
                        raise ValueError
                    out[name] = str(value).strip().lower() in ("true", "1", "yes")
            except (TypeError, ValueError):
                raise ToolError(f"Argument '{name}' must be {kind}, got {value!r}") from None
        return out

    def describe(self, hidden: set | frozenset = frozenset()) -> str:
        return "\n".join(t.doc() for n, t in sorted(self._tools.items()) if n not in hidden)

    def execute(self, ctx: ToolContext, name: str, args: dict) -> ToolResult:
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(False, f"Unknown tool '{name}'. Available: {', '.join(self.names())}")
        if not isinstance(args, dict):
            return ToolResult(False, "Tool arguments must be a JSON object.")
        ctx.last_meta = None
        try:
            args = self.validate(tool, args)
            if (any(OMITTED in v for v in args.values() if isinstance(v, str))
                    and not self._file_holds(ctx, args.get("path"), OMITTED)):
                raise ToolError("Refused: the arguments contain shortened history text, not the real content. "
                                "Read the file and send the full text.")
            if (any(REDACTED in v for v in args.values() if isinstance(v, str))
                    and not self._file_holds(ctx, args.get("path"), REDACTED)):
                raise ToolError(f"Refused: the arguments contain the {REDACTED} placeholder. That is a masked "
                                "secret, not real content; writing it would destroy the original value.")
            out = tool.func(ctx, args)
            return ToolResult(True, truncate(ctx.redact(out if isinstance(out, str) else str(out))), ctx.last_meta)
        except ToolError as e:
            return ToolResult(False, truncate(ctx.redact(str(e))))
        except KeyError as e:
            return ToolResult(False, f"Missing required argument: {e}")
        except Exception as e:  # tools must never crash the agent loop
            return ToolResult(False, ctx.redact(f"{e.__class__.__name__}: {e}"))


def default_registry() -> ToolRegistry:
    from . import filesystem, git, history, processes, project, terminal, testing, web
    reg = ToolRegistry()
    for mod in (filesystem, terminal, processes, git, testing, web, project, history):
        for t in mod.TOOLS:
            reg.register(t)
    return reg
