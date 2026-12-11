"""Hard reset: permanently erase CodeDroid's data, API keys and projects."""
from __future__ import annotations

import os
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path

from . import settings as cfg


@dataclass
class Target:
    label: str
    path: Path
    files: int = 0
    size: int = 0
    problem: str = ""


@dataclass
class ResetReport:
    deleted: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def dir_stats(path: Path) -> tuple[int, int]:
    files = size = 0
    for dirpath, _dirs, names in os.walk(path):
        for n in names:
            files += 1
            try:
                size += os.lstat(os.path.join(dirpath, n)).st_size
            except OSError:
                pass
    return files, size


def check_safe(path: Path) -> str:
    """Return '' if deleting `path` is safe, otherwise the reason it is refused."""
    try:
        p = path.expanduser().resolve()
        home = Path.home().resolve()
        app = cfg.BASE_DIR.resolve()
    except OSError as e:
        return str(e)
    if p == Path(p.anchor) or len(p.parts) < 3:
        return "path is too close to the filesystem root"
    if p == home or p in home.parents:
        return "path is your home directory (or above it)"
    if p == app or p in app.parents or app in p.parents:
        return "path overlaps the CodeDroid program folder"
    return ""


def plan() -> list[Target]:
    """What a hard reset would delete (nested targets are merged into the outer one)."""
    raw = [("CodeDroid data (database, saved API keys, backups, logs, history)", cfg.DATA_DIR),
           ("All projects and their files", cfg.PROJECTS_DIR)]
    targets: list[Target] = []
    for label, path in raw:
        t = Target(label, path.expanduser())
        t.problem = check_safe(t.path)
        if t.path.exists() and not t.problem:
            t.files, t.size = dir_stats(t.path)
        targets.append(t)
    resolved = [t.path.resolve() for t in targets]
    keep: list[Target] = []
    for i, t in enumerate(targets):
        inside_other = any(j != i and resolved[j] in resolved[i].parents for j in range(len(targets)))
        if not inside_other:
            keep.append(t)
    return keep


def _wipe_file(path: str) -> None:
    """Best-effort overwrite of sensitive small files before they are unlinked."""
    try:
        size = os.lstat(path).st_size
        if os.path.islink(path) or size > 50 * 1024 * 1024:
            return
        with open(path, "r+b") as fh:
            fh.write(b"\0" * size)
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:
        pass


def _onerror(func, path, _exc):
    try:
        os.chmod(path, stat.S_IRWXU)
        func(path)
    except OSError:
        pass


def hard_reset(targets: list[Target] | None = None) -> ResetReport:
    """Permanently delete every target (no trash, no backups). Caller closes the DB first."""
    report = ResetReport()
    for t in targets if targets is not None else plan():
        if t.problem:
            report.errors.append(f"Skipped {t.path}: {t.problem}")
            continue
        if not t.path.exists():
            continue
        for dirpath, _d, names in os.walk(t.path):
            for n in names:
                if n == ".env" or n.endswith((".db", ".db-journal", ".db-wal", ".db-shm")):
                    _wipe_file(os.path.join(dirpath, n))
        shutil.rmtree(t.path, onerror=_onerror)
        if t.path.exists():
            report.errors.append(f"Could not fully delete {t.path}")
        else:
            report.deleted.append(str(t.path))
    for k in cfg.KEY_NAMES:
        os.environ.pop(k, None)
    return report
