"""Decides, from what actually happened, whether the agent is getting anywhere.

Every tool call is classified (inspect / modify / execute / verify) and judged by its outcome.
Loops are detected by remembering every (call, outcome) since the project last changed, so
A,B,C,A,B,C is caught just like A,A,A.
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections import Counter

INSPECT, MODIFY, EXECUTE, VERIFY, POLL = "inspect", "modify", "execute", "verify", "poll"

_KINDS = {
    "read_file": INSPECT, "list_dir": INSPECT, "search_files": INSPECT, "project_info": INSPECT,
    "check_toolchain": INSPECT, "git_status": INSPECT, "git_diff": INSPECT, "git_log": INSPECT,
    "web_search": INSPECT, "web_fetch": INSPECT, "search_history": INSPECT,
    "write_file": MODIFY, "append_file": MODIFY, "edit_file": MODIFY, "make_dir": MODIFY, "delete_path": MODIFY,
    "move_path": MODIFY, "git_init": MODIFY, "git_commit": MODIFY, "git_branch": MODIFY,
    "run_command": EXECUTE, "start_process": EXECUTE, "stop_process": EXECUTE, "restart_process": EXECUTE,
    "run_tests": VERIFY, "list_processes": POLL, "process_logs": POLL,
}
_READ_ONLY_CMD = {"cat", "ls", "head", "tail", "grep", "rg", "find", "wc", "pwd", "tree", "stat", "file", "du", "which"}
_TRIVIAL_CMD = {"echo", "printf", "true", "cd", "mkdir", "touch", "sleep", "env", "date", "whoami", "clear", "export"}
_SETUP_CMD = re.compile(r"^\s*(?:pip3?|pkg|apt(?:-get)?|npm (?:i|install|ci|init)|yarn (?:add|install)|git)\b")
_CHECKERS = {"pytest", "mypy", "ruff", "flake8", "pylint", "eslint", "tsc", "jest", "vitest", "gcc", "g++",
             "clang", "clang++", "javac", "rustc"}
_INTERPRETERS = {"python", "python3", "node", "deno", "bun", "ruby", "php", "bash", "sh", "java", "lua", "perl", "curl"}
_BUILD_TOOLS = {"npm", "yarn", "pnpm", "make", "cargo", "go", "gradle", "mvn"}
_BUILD_GOALS = {"test", "check", "build", "lint", "run", "start", "vet", "verify", "typecheck"}
CODE_EXT = (".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".java", ".kt", ".c", ".cc", ".cpp", ".h",
            ".rs", ".go", ".rb", ".php", ".sh", ".lua", ".swift", ".cs", ".pl")

BLOCK_REPEAT = 3        # the Nth identical call with an identical outcome is not executed again
WARN_REPEAT = 2


def _segments(cmd: str) -> list[list[str]]:
    """[program, args...] for every part of a shell command line."""
    out = []
    for segment in re.split(r"&&|\|\||[;|\n]", cmd):
        try:
            words = shlex.split(segment)
        except ValueError:
            words = segment.split()
        words = [w for w in words if not re.match(r"^[A-Za-z_]\w*=", w)]
        if words:
            path = words[0]
            out.append([path if path.startswith("./") else path.rsplit("/", 1)[-1], *words[1:]])
    return out


def _runs_something(words: list[str]) -> bool:
    prog, args = words[0], words[1:]
    if args and all(a in ("--version", "-v", "-V", "--help", "-h") for a in args):
        return False
    if prog in _CHECKERS or prog.startswith("./") or "--check" in args:
        return True
    if prog in _BUILD_TOOLS:
        return prog == "make" or any(a in _BUILD_GOALS for a in args[:2])
    return prog in _INTERPRETERS


def classify(name: str, args: dict, modified: set[str] | None = None) -> str:
    kind = _KINDS.get(name, EXECUTE)
    if name != "run_command":
        return kind
    cmd = str(args.get("command", ""))
    segments = _segments(cmd)
    if not segments:
        return EXECUTE
    heads = [s[0] for s in segments]
    if all(h in _READ_ONLY_CMD or h in _TRIVIAL_CMD for h in heads) and ">" not in cmd and "-delete" not in cmd:
        return INSPECT
    if _SETUP_CMD.match(cmd):
        return EXECUTE
    return VERIFY if any(map(_runs_something, segments)) else EXECUTE


def signature(name: str, args: dict) -> str:
    raw = name + json.dumps(args, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8", "replace")).hexdigest()


class ProgressTracker:
    def __init__(self, implementation: bool = True, inspect_budget: int = 12, stamp=None):
        self.stamp = stamp or (lambda name, args: "")   # on-disk state of what a call looks at
        self.implementation = implementation        # does the request ask for something to change?
        self.inspect_budget = inspect_budget if implementation else inspect_budget * 4
        self.modified: set[str] = set()             # files this run wrote, edited, moved or deleted
        self.written: set[str] = set()              # ... of which these have new content to test
        self.removed: set[str] = set()              # ... and these were deleted or moved away
        self.changes = 0                            # successful state changes
        self.check_after_change: bool | None = None  # result of the last verification since the last change
        self.checks: list[tuple[str, bool]] = []
        self.commands: list[tuple[str, bool]] = []
        self.inspected: list[str] = []
        self.failed: list[str] = []
        self.successes = 0
        self.inspections_since_change = 0
        self.stale_turns = 0                        # consecutive turns that produced nothing new
        self.max_same = 1                           # most repeats of one (call, outcome) since the last change
        self._seen: Counter = Counter()             # (signature, outcome) since the last change
        self._last: dict[str, str] = {}             # signature -> last outcome key
        self._turn_new = False

    def _signature(self, name: str, args: dict) -> str:
        return signature(name, args) + self.stamp(name, args)   # an outside edit makes it a new call

    # ---------------------------------------------------------------- gate
    def should_block(self, name: str, args: dict) -> str | None:
        """A reason not to execute this call, or None."""
        kind = classify(name, args, self.modified)
        if kind == POLL:
            return None
        sig = self._signature(name, args)
        last = self._last.get(sig)
        if last and self._seen[(sig, last)] >= BLOCK_REPEAT:
            return (f"Not executed: you already made this exact call {self._seen[(sig, last)]} times with the same "
                    "result and nothing has changed since. Use what you have and take a different action.")
        if kind == INSPECT and self.implementation and self.inspections_since_change >= self.inspect_budget * 2:
            return (f"Not executed: {self.inspections_since_change} inspections without changing anything. "
                    "Create or edit the file now (write_file / edit_file), or call finish with status 'blocked' "
                    "and say exactly what is missing.")
        return None

    def blocked_call(self, name: str, args: dict) -> None:
        sig = self._signature(name, args)
        key = (sig, self._last.get(sig, ""))
        self._seen[key] += 1
        self.max_same = max(self.max_same, self._seen[key])

    # ---------------------------------------------------------------- outcomes
    def record(self, name: str, args: dict, ok: bool, output: str) -> None:
        kind = classify(name, args, self.modified)
        sig = self._signature(name, args)
        stable = re.sub(r"[0-9]+(?:[.][0-9]+)?s\b", "", output)      # timings differ between identical runs
        outcome = hashlib.sha1(f"{ok}{stable}".encode("utf-8", "replace")).hexdigest()
        self._last[sig] = outcome
        self._seen[(sig, outcome)] += 1
        count = self._seen[(sig, outcome)]
        new = count == 1
        label = str(args.get("path") or args.get("command") or args.get("name") or name)[:120]
        if name in ("run_command", "run_tests"):
            self.commands.append((str(args.get("command") or "tests")[:120], ok))
        if ok:
            self.successes += 1
        else:
            self.failed.append(f"{name} {label}")
        changed = ok and (kind == MODIFY and not output.startswith("No changes")
                          or (kind == EXECUTE and new and name == "run_command"))
        if ok and kind == MODIFY and changed:
            for key in ("path", "dst", "src"):
                if args.get(key):
                    self.modified.add(str(args[key]))
            gone = args.get("path") if name == "delete_path" else args.get("src") if name == "move_path" else None
            if gone:
                self.removed.add(str(gone))
                self.written.discard(str(gone))
            made = args.get("dst") if name == "move_path" else None if name == "delete_path" else args.get("path")
            if made:
                self.written.add(str(made))
                self.removed.discard(str(made))
        if changed:
            # The project moved on: earlier reads and runs may legitimately be repeated.
            self.changes += 1
            self.inspections_since_change = 0
            self.check_after_change = None
            self._seen = Counter({(sig, outcome): count})
            self.max_same = count
        else:
            self.max_same = max(self.max_same, count)
        if kind == VERIFY:
            self.check_after_change = ok
            self.checks.append((label, ok))
        if kind == INSPECT:
            self.inspections_since_change += 1
            if ok and label not in self.inspected:
                self.inspected.append(label)
        if new and not output.startswith("No changes") and "is UNCHANGED since you read it" not in output:
            self._turn_new = True

    def end_turn(self) -> None:
        self.stale_turns = 0 if self._turn_new else self.stale_turns + 1
        self._turn_new = False

    # ---------------------------------------------------------------- advice & facts
    def advice(self) -> str:
        if self.implementation and self.inspections_since_change >= self.inspect_budget:
            return (f"You have inspected {self.inspections_since_change} times without implementing anything. "
                    "You have enough context: write or edit the needed file now.")
        if self.stale_turns >= 2 or self.max_same >= WARN_REPEAT + 1:
            return ("You are repeating calls that return what you already know. Do the next different step: "
                    "implement, test, or call finish.")
        return ""

    @property
    def code_changed(self) -> bool:
        return any(p.lower().endswith(CODE_EXT) for p in self.written)

    def facts(self) -> str:
        """A compact record that survives context trimming."""
        rows = []
        if self.modified:
            rows.append("Files changed: " + ", ".join(sorted(self.modified)[:30]))
        if self.inspected:
            rows.append("Already inspected: " + ", ".join(self.inspected[-30:]))
        if self.commands:
            rows.append("Commands: " + "; ".join(f"{c} -> {'ok' if ok else 'FAILED'}" for c, ok in self.commands[-6:]))
        if self.failed:
            rows.append("Recent failures: " + "; ".join(self.failed[-5:]))
        return "\n".join(rows)
