"""Test runner that auto-detects the project's test framework."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from .base import Tool, ToolContext, ToolError, truncate
from .terminal import is_destructive, run_process


def detect_test_command(root: Path) -> str | None:
    def has(*names):
        return any((root / n).exists() for n in names)

    if has("pytest.ini", "tox.ini", "conftest.py") or (root / "tests").is_dir() or list(root.glob("test_*.py")):
        py = sys.executable or "python3"
        # prefer pytest when available, else stdlib unittest
        probe_code, _, _ = run_process(f"{py} -c 'import pytest'", root, 15)
        if probe_code == 0:
            return f"{py} -m pytest -q"
        return f"{py} -m unittest discover -v"
    if has("package.json"):
        try:
            import json
            scripts = json.loads((root / "package.json").read_text()).get("scripts", {})
            if "test" in scripts:
                return "npm test --silent"
        except (OSError, ValueError):
            pass
    if has("Cargo.toml"):
        return "cargo test"
    if has("go.mod"):
        return "go test ./..."
    if has("Makefile"):
        try:
            if "\ntest:" in "\n" + (root / "Makefile").read_text():
                return "make test"
        except OSError:
            pass
    if has("pom.xml"):
        return "mvn -q test"
    if has("CMakeLists.txt"):
        return "ctest --output-on-failure"
    return None


def run_tests(ctx: ToolContext, a: dict) -> str:
    cmd = a.get("command") or detect_test_command(ctx.root)
    if not cmd:
        raise ToolError("No tests detected. Create tests (e.g. tests/test_*.py) or pass an explicit 'command'.")
    first = cmd.split()[0]
    if first not in ("python", "python3", sys.executable) and not shutil.which(first):
        raise ToolError(f"Test runner '{first}' is not installed. Install it first (Termux: pkg install ...).")
    timeout = min(int(a.get("timeout", max(ctx.command_timeout, 180))), 900)
    kind = "destructive" if is_destructive(cmd) else "command"
    if a.get("command") and not ctx.ask(kind, f"Run tests: {cmd}", ""):
        raise ToolError("User declined.")
    code, out, timed_out = run_process(cmd, ctx.root, timeout, ctx.on_output, cancelled=ctx.cancelled)
    out = truncate(out.strip("\n"))
    if timed_out:
        raise ToolError(f"Tests timed out after {timeout}s.\n$ {cmd}\n{out}")
    if code != 0:
        raise ToolError(f"TESTS FAILED\n$ {cmd}\n{out}\n[exit code {code}]")
    return f"TESTS PASSED\n$ {cmd}\n{out}\n[exit code 0]"


TOOLS = [
    Tool("run_tests", "Run the project's tests (auto-detects pytest/unittest/npm/cargo/go/make).",
         {"command": "str, optional override", "timeout": "int, optional"}, run_tests, "testing"),
]
