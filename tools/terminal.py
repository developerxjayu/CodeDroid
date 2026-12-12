"""Terminal command execution with timeouts and destructive-command detection."""
from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time

from .base import Tool, ToolContext, ToolError, truncate

DESTRUCTIVE_PATTERNS = [
    r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+|--recursive|--force)",
    r"\brm\b.*\s/(\s|$)", r"(^|[;&|]\s*)rm\s", r"\bfind\b.*\s-(delete|exec\s+rm)\b",
    r"\brmdir\b", r"\bunlink\b", r"\bshred\b", r"\bmkfs", r"\bdd\s+.*of=", r"\bfdisk\b",
    r">\s*/dev/(sd|nvme|mmcblk)", r"\bchmod\s+(-R\s+)?[0-7]*777", r"\bchown\s+-R",
    r"\bgit\s+(reset\s+--hard|clean\s+-[a-z]*f|push\s+.*(--force|-f\b)|checkout\s+--\s|branch\s+-D)",
    r"\bpkg\s+(uninstall|remove)", r"\bapt(-get)?\s+(remove|purge)", r"\bpip3?\s+uninstall",
    r"\bnpm\s+uninstall\s+-g", r"\bkill(all)?\s+-9", r"\bpkill\b", r"\bshutdown\b", r"\breboot\b",
    r"\bsudo\b", r"\bsu\b\s", r"\bcurl\b.*\|\s*(ba)?sh", r"\bwget\b.*\|\s*(ba)?sh",
    r":\(\)\s*\{.*\};:", r"\btruncate\b", r"\bmv\s+.*\s+/dev/null",
]
_DESTRUCTIVE = [re.compile(p) for p in DESTRUCTIVE_PATTERNS]


def is_destructive(cmd: str) -> bool:
    return any(rx.search(cmd) for rx in _DESTRUCTIVE)


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def run_process(cmd: str, cwd, timeout: int, on_output=None, env: dict | None = None,
                cancelled=None) -> tuple[int, str, bool]:
    """Run a shell command. Returns (exit_code, combined_output, timed_out).

    If `cancelled()` turns true the process group is killed and KeyboardInterrupt is raised, so a cancelled
    agent run does not sit waiting for a long command.
    """
    full_env = os.environ.copy()
    full_env.update(env or {})
    # Never leak provider keys into child processes the agent launches.
    for k in ("NVIDIA_API_KEY", "GEMINI_API_KEY", "TAVILY_API_KEY"):
        full_env.pop(k, None)
    full_env.setdefault("PYTHONUNBUFFERED", "1")
    proc = subprocess.Popen(cmd, shell=True, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True, errors="replace", env=full_env,
                            start_new_session=True, bufsize=1)
    chunks: list[str] = []

    def reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            chunks.append(line)
            if on_output:
                try:
                    on_output(line)
                except Exception:
                    pass

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    timed_out = False
    deadline = time.monotonic() + timeout
    while True:
        try:
            proc.wait(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            if cancelled is not None and cancelled():
                _kill_group(proc)
                proc.wait()
                t.join(timeout=1)
                raise KeyboardInterrupt
            if time.monotonic() >= deadline:
                timed_out = True
                _kill_group(proc)
                proc.wait()
                break
    t.join(timeout=3)
    return proc.returncode if proc.returncode is not None else -1, "".join(chunks), timed_out


def run_command(ctx: ToolContext, a: dict) -> str:
    cmd = str(a["command"]).strip()
    if not cmd:
        raise ToolError("Empty command.")
    timeout = min(int(a.get("timeout", ctx.command_timeout)), 900)
    kind = "destructive" if is_destructive(cmd) else "command"
    if kind == "destructive":
        allowed = ctx.ask("destructive", f"Run destructive command: {cmd}", "")
    else:
        allowed = ctx.ask("command", f"Run command: {cmd}", "")
    if not allowed:
        raise ToolError("User declined to run the command.")
    code, out, timed_out = run_process(cmd, ctx.root, timeout, ctx.on_output, cancelled=ctx.cancelled)
    out = truncate(out.strip("\n"))
    if timed_out:
        raise ToolError(f"Command timed out after {timeout}s and was killed.\n$ {cmd}\n{out}")
    status = "exit code 0" if code == 0 else f"exit code {code}"
    if code != 0:
        raise ToolError(f"$ {cmd}\n{out}\n[{status}]")
    return f"$ {cmd}\n{out}\n[{status}]"


TOOLS = [
    Tool("run_command", "Run a shell command in the project directory. Destructive commands require user approval.",
         {"command": "str", "timeout": "int seconds, optional"}, run_command, "terminal"),
]
