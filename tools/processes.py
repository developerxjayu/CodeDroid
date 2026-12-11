"""Background processes (servers, bots): start, stop, restart, list, read logs.

Definitions are stored in the database, so after CodeDroid restarts a user can still say
"stop the telegram bot" and it works. Processes run in their own session and keep running
after CodeDroid exits.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from pathlib import Path

from .base import Tool, ToolContext, ToolError, truncate
from .terminal import is_destructive

_CHILDREN: dict[int, subprocess.Popen] = {}   # children we spawned (lets us reap zombies)
NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,40}$")


def _proc_ident(pid: int) -> tuple[str | None, str | None]:
    """(start-time token, state) from /proc, used to detect pid reuse. (None, None) if unavailable."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            rest = fh.read().rsplit(")", 1)[1].split()
        return rest[19], rest[0]
    except (OSError, IndexError):
        return None, None


def is_alive(pid: int | None, ident: str | None = None) -> bool:
    if not pid:
        return False
    child = _CHILDREN.get(pid)
    if child is not None:
        if child.poll() is not None:
            _CHILDREN.pop(pid, None)
            return False
        return True
    start, state = _proc_ident(pid)
    if start is not None:
        return state != "Z" and (not ident or ident == start)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate(pid: int, timeout: float = 8.0) -> bool:
    """SIGTERM the process group, escalate to SIGKILL. Returns True when it is gone."""
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return True
    if pgid == os.getpgrp():
        raise ToolError("Refusing to signal CodeDroid's own process group.")
    for sig, wait in ((signal.SIGTERM, timeout), (signal.SIGKILL, 3.0)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break
        end = time.time() + wait
        while time.time() < end:
            if not is_alive(pid):
                break
            time.sleep(0.1)
        if not is_alive(pid):
            break
    child = _CHILDREN.pop(pid, None)
    if child is not None:
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    return not is_alive(pid)


def _db(ctx: ToolContext):
    db = getattr(ctx.settings, "db", None)
    if db is None:
        raise ToolError("Background processes need the CodeDroid database (not available here).")
    return db


def _name(raw) -> str:
    name = str(raw or "").strip()
    if not NAME_RE.match(name):
        raise ToolError("Process name must be 1-40 characters: letters, digits, '.', '_' or '-'.")
    return name


def _log_path(ctx: ToolContext, name: str) -> Path:
    base = ctx.log_dir or (ctx.backup_dir / "logs")
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{name}.log"


def _tail(path: str | Path | None, lines: int = 20) -> str:
    if not path or not Path(path).is_file():
        return "(no log yet)"
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - 65536))
        data = fh.read().decode("utf-8", errors="replace")
    out = "\n".join(data.splitlines()[-lines:])
    return out or "(log is empty)"


def _uptime(row: dict) -> str:
    if not row.get("started_at"):
        return "-"
    secs = int(time.time() - row["started_at"])
    if secs < 90:
        return f"{secs}s"
    if secs < 5400:
        return f"{secs // 60}m"
    return f"{secs / 3600:.1f}h"


def refresh(db, row: dict) -> dict:
    """Sync the stored status with reality."""
    alive = is_alive(row.get("pid"), row.get("ident"))
    if row["status"] == "running" and not alive:
        db.set_process_stopped(row["id"])
        row = dict(row, status="stopped")
    elif row["status"] != "running" and alive:
        row = dict(row, status="running")
    return row


def running_count(db, project_id: int | None = None, all_projects: bool = True) -> int:
    rows = db.list_processes(project_id, all_projects=all_projects)
    return sum(1 for r in rows if r["status"] == "running" and is_alive(r["pid"], r["ident"]))


def start_process(ctx: ToolContext, a: dict) -> str:
    name = _name(a.get("name"))
    db = _db(ctx)
    row = db.get_process(ctx.project_id, name)
    command = str(a.get("command") or "").strip() or (row["command"] if row else "")
    if not command:
        raise ToolError(f"No saved command for '{name}'. Pass 'command' (e.g. \"python bot.py\").")
    if row and is_alive(row["pid"], row["ident"]):
        raise ToolError(f"'{name}' is already running (pid {row['pid']}). Use restart_process or stop_process.")
    kind = "destructive" if is_destructive(command) else "command"
    if not ctx.ask(kind, f"Start background process '{name}': {command}", ""):
        raise ToolError("User declined to start the process.")
    log = _log_path(ctx, name)
    row = db.upsert_process(ctx.project_id, name, command, str(ctx.root), str(log))
    env = os.environ.copy()
    for k in ("NVIDIA_API_KEY", "GEMINI_API_KEY", "TAVILY_API_KEY"):
        env.pop(k, None)
    env.setdefault("PYTHONUNBUFFERED", "1")
    with open(log, "ab") as logf:
        logf.write(f"\n--- started {time.strftime('%Y-%m-%d %H:%M:%S')}: {command}\n".encode())
        logf.flush()
        proc = subprocess.Popen(command, shell=True, cwd=str(ctx.root), stdout=logf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    _CHILDREN[proc.pid] = proc
    ident, _ = _proc_ident(proc.pid)
    db.set_process_running(row["id"], proc.pid, ident or "")
    end = time.time() + max(0.0, min(float(a.get("wait", 2)), 30))
    while time.time() < end and proc.poll() is None:
        time.sleep(0.1)
    if proc.poll() is not None:
        _CHILDREN.pop(proc.pid, None)
        db.set_process_stopped(row["id"])
        raise ToolError(f"'{name}' exited right away with code {proc.returncode}.\n--- log ---\n{_tail(log, 25)}")
    return (f"Started '{name}' in the background (pid {proc.pid}).\nCommand: {command}\nLog file: {log}\n"
            f"--- output so far ---\n{_tail(log, 15)}")


def stop_process(ctx: ToolContext, a: dict) -> str:
    db = _db(ctx)
    if str(a.get("name", "")).strip().lower() == "all":
        rows = [r for r in db.list_processes(ctx.project_id) if is_alive(r["pid"], r["ident"])]
        if not rows:
            return "No running background processes."
        out = [stop_process(ctx, {"name": r["name"]}) for r in rows]
        return "\n".join(out)
    name = _name(a.get("name"))
    row = db.get_process(ctx.project_id, name)
    if not row:
        raise ToolError(f"No background process named '{name}'. Use list_processes.")
    if not is_alive(row["pid"], row["ident"]):
        db.set_process_stopped(row["id"])
        return f"'{name}' was not running."
    if not _terminate(row["pid"]):
        raise ToolError(f"Could not stop '{name}' (pid {row['pid']}).")
    db.set_process_stopped(row["id"])
    return f"Stopped '{name}' (pid {row['pid']})."


def restart_process(ctx: ToolContext, a: dict) -> str:
    name = _name(a.get("name"))
    db = _db(ctx)
    row = db.get_process(ctx.project_id, name)
    if not row:
        raise ToolError(f"No background process named '{name}'. Use start_process with a command first.")
    if is_alive(row["pid"], row["ident"]):
        stop_process(ctx, {"name": name})
    return start_process(ctx, {"name": name, "command": a.get("command", ""), "wait": a.get("wait", 2)})


def list_processes(ctx: ToolContext, a: dict) -> str:
    db = _db(ctx)
    rows = [refresh(db, r) for r in db.list_processes(ctx.project_id, all_projects=bool(a.get("all")))]
    if not rows:
        return "No background processes saved for this project."
    lines = []
    for r in rows:
        state = f"RUNNING pid {r['pid']} up {_uptime(r)}" if r["status"] == "running" else "stopped"
        lines.append(f"- {r['name']}: {state}\n    command: {r['command']}")
    return "\n".join(lines)


def process_logs(ctx: ToolContext, a: dict) -> str:
    name = _name(a.get("name"))
    row = _db(ctx).get_process(ctx.project_id, name)
    if not row:
        raise ToolError(f"No background process named '{name}'.")
    n = max(1, min(int(a.get("lines", 40)), 400))
    return truncate(f"Last {n} log lines of '{name}':\n{_tail(row['log_path'], n)}")


def stop_all(db) -> int:
    """Stop every tracked background process (used by hard reset). Returns how many were stopped."""
    n = 0
    for r in db.list_processes(all_projects=True):
        if is_alive(r["pid"], r["ident"]):
            try:
                if _terminate(r["pid"]):
                    n += 1
            except ToolError:
                pass
            db.set_process_stopped(r["id"])
    return n


TOOLS = [
    Tool("start_process", "Start a long-running program (web server, bot) in the background. "
         "Reuses the saved command if only 'name' is given.",
         {"name": "str e.g. telegram-bot", "command": "str, optional if saved", "wait": "seconds to watch for early crash, optional"},
         start_process, "process"),
    Tool("stop_process", "Stop a background process by name, or name='all'.", {"name": "str"}, stop_process, "process"),
    Tool("restart_process", "Stop then start a background process.", {"name": "str"}, restart_process, "process"),
    Tool("list_processes", "List saved background processes and whether they are running.",
         {"all": "bool, include other projects, optional"}, list_processes, "process"),
    Tool("process_logs", "Show the latest output of a background process.",
         {"name": "str", "lines": "int, optional"}, process_logs, "process"),
]
