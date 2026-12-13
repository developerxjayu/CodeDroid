"""Git tools (thin wrappers over the git CLI)."""
from __future__ import annotations

import shlex
import re
import shutil
from pathlib import Path

from .base import Tool, ToolContext, ToolError
from .security import is_env_file, is_secret_file
from .terminal import run_process


def _git(ctx: ToolContext, args: str, timeout: int = 60) -> str:
    if not shutil.which("git"):
        raise ToolError("git is not installed. In Termux: pkg install git")
    code, out, timed_out = run_process(f"git {args}", ctx.root, timeout)
    if timed_out:
        raise ToolError("git command timed out.")
    if code != 0:
        raise ToolError(out.strip() or f"git exited with {code}")
    return out.strip() or "(no output)"


def git_init(ctx, a):
    return _git(ctx, "init")


def git_status(ctx, a):
    return _git(ctx, "status --short --branch")


def git_diff(ctx, a):
    target = f" -- {shlex.quote(a['path'])}" if a.get("path") else ""
    staged = " --staged" if a.get("staged") else ""
    return _hide_secret_diffs(_git(ctx, f"diff{staged}{target}"))


def _hide_secret_diffs(out: str) -> str:
    """Drop the hunks of credential files: their unchanged lines would be sent to the provider."""
    parts = re.split(r"(?m)^(?=diff --git )", out)
    for i, part in enumerate(parts):
        m = re.match(r"diff --git a/(.*?) b/(.*)", part)
        if m and any(is_env_file(Path(f)) or is_secret_file(Path(f)) for f in m.groups()):
            parts[i] = f"{m.group(0)}\n(diff not shown: credential file)\n"
    return "".join(parts)


def git_log(ctx, a):
    n = min(int(a.get("count", 10)), 50)
    return _git(ctx, f"log --oneline --decorate -n {n}")


def git_commit(ctx, a):
    msg = str(a["message"]).strip()
    if not msg:
        raise ToolError("Commit message required.")
    if not ctx.ask("edit", f"git commit -m {msg!r} (stages all changes)", _git(ctx, "status --short")):
        raise ToolError("User declined the commit.")
    _git(ctx, "add -A")
    staged = _git(ctx, "diff --cached --name-only --diff-filter=ACMR")
    secret = [f for f in staged.splitlines() if is_env_file(Path(f)) or is_secret_file(Path(f))]
    for f in secret:
        _git(ctx, f"reset -q -- {shlex.quote(f)}")
    out = _git(ctx, f"-c user.name=CodeDroid -c user.email=codedroid@localhost commit -m {shlex.quote(msg)}")
    if secret:
        out += f"\nLeft out of the commit (credentials): {', '.join(secret)}. Add them to .gitignore."
    return out


def git_branch(ctx, a):
    name = a.get("name")
    if not name:
        return _git(ctx, "branch --list")
    if str(name).startswith("-"):
        raise ToolError("Branch names cannot start with '-'.")
    return _git(ctx, f"checkout -b {shlex.quote(name)}")


TOOLS = [
    Tool("git_init", "Initialise a git repository.", {}, git_init, "git"),
    Tool("git_status", "Show git status.", {}, git_status, "git"),
    Tool("git_diff", "Show git diff.", {"path": "str, optional", "staged": "bool, optional"}, git_diff, "git"),
    Tool("git_log", "Show recent commits.", {"count": "int, optional"}, git_log, "git"),
    Tool("git_commit", "Stage everything and commit (asks the user).", {"message": "str"}, git_commit, "git"),
    Tool("git_branch", "List branches, or create+switch to a new one when name is given.",
         {"name": "str, optional"}, git_branch, "git"),
]
