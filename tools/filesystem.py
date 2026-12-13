"""File operation tools with diffs, backups and approval for modifications."""
from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import shutil
from pathlib import Path

from .base import Tool, ToolContext, ToolError, make_diff
from .security import is_env_file, is_secret_file, mask_env_text

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "target", "build", "dist", ".idea"}
MAX_FILE = 5_000_000        # larger files are not loaded into memory (Termux)
PAGE_CHARS = 10_000         # one read_file reply; kept below the tool-output limit so nothing is cut silently


def _read_bytes(full) -> bytes:
    if full.stat().st_size > MAX_FILE:
        raise ToolError(f"{full.name} is larger than {MAX_FILE // 1_000_000} MB; inspect it with run_command "
                        "(grep, head, sed -n).")
    data = full.read_bytes()
    if b"\x00" in data[:8192]:
        raise ToolError(f"{full.name} looks like a binary file.")
    return data


def _read_text(full) -> str:
    """For display and diffs only: undecodable bytes are replaced."""
    return _read_bytes(full).decode("utf-8", errors="replace")


def _read_exact(full) -> str:
    """For anything that writes the file back: never alter bytes we were not asked to change."""
    try:
        return _read_bytes(full).decode("utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"{full.name} is not UTF-8 text; editing it would corrupt it.") from None


def file_digest(full) -> str:
    h = hashlib.sha256()
    with open(full, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _shown_diff(full, diff: str) -> str:
    """The diff the model gets back. Credential files would leak their unchanged lines through it."""
    if is_env_file(full) or is_secret_file(full):
        return "(diff not shown: credential file)"
    return diff


def read_file(ctx: ToolContext, a: dict) -> str:
    full = ctx.resolve(a["path"])
    if not full.is_file():
        raise ToolError(f"File not found: {a['path']}")
    name = ctx.rel(full)
    if is_secret_file(full) and not ctx.ask("secret", f"Send the credential file {name} to the AI provider?", ""):
        raise ToolError(f"{name} holds credentials and the user declined to share it.")
    text = _read_text(full)
    if is_env_file(full):
        text = mask_env_text(text)
    lines = text.splitlines()
    start = max(int(a.get("start_line") or 1), 1)
    end = min(int(a.get("end_line") or len(lines)), len(lines))
    digest = file_digest(full)
    body, size, last = [], 0, start - 1
    for i in range(start, end + 1):
        row = f"{i:>5}| {lines[i - 1]}"
        if len(row) > 2000:
            row = row[:2000] + " ...[long line cut]"
        if body and size + len(row) > PAGE_CHARS:
            break
        body.append(row)
        size += len(row) + 1
        last = i
    want = {"path": name, "sha": digest, "start": start, "end": last}
    if body and ctx.in_context and ctx.in_context(want):
        return (f"{name} is UNCHANGED since you read it: lines {start}-{last} are already above in this "
                "conversation. Use that content and continue with the task. (Asking again will resend it.)")
    ctx.last_meta = {"path": name, "sha": digest, "start": start, "end": last}
    more = f"\n[showing lines {start}-{last} of {len(lines)}; continue with start_line={last + 1}]" if last < end else ""
    return f"{name} ({len(lines)} lines)\n" + "\n".join(body) + more


def write_file(ctx: ToolContext, a: dict) -> str:
    full = ctx.resolve(a["path"])
    content = a["content"]
    if not isinstance(content, str):
        raise ToolError("'content' must be a string.")
    if full.is_dir():
        raise ToolError(f"{a['path']} is a directory.")
    if full.exists():
        old = _read_text(full)
        if full.read_bytes() == content.encode("utf-8"):
            return f"No changes: {ctx.rel(full)} already has this content."
        diff = make_diff(old, content, ctx.rel(full))
        if not ctx.ask("edit", f"Overwrite {ctx.rel(full)}", diff):
            raise ToolError("User declined the file change.")
        bak = ctx.backup(full)
        note = f" (backup: {bak.name})" if bak else ""
    else:
        note = ""
        full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(content, encoding="utf-8")
    return f"Wrote {ctx.rel(full)} ({len(content.splitlines())} lines){note}"


def append_file(ctx: ToolContext, a: dict) -> str:
    """Add text to the end of a file (creating it if needed). Used to write big files in parts."""
    full = ctx.resolve(a["path"])
    content = a["content"]
    if not isinstance(content, str):
        raise ToolError("'content' must be a string.")
    if full.is_dir():
        raise ToolError(f"{a['path']} is a directory.")
    full.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_exact(full) if full.exists() else ""
    sep = "" if (not existing or existing.endswith("\n") or content.startswith("\n")) else "\n"
    if existing and not ctx.ask("edit", f"Append {len(content.splitlines())} line(s) to {ctx.rel(full)}",
                                make_diff(existing, existing + sep + content, ctx.rel(full))):
        raise ToolError("User declined the file change.")
    if existing:
        ctx.backup(full)
    with open(full, "a", encoding="utf-8") as fh:
        fh.write(sep + content)
    total = len((existing + sep + content).splitlines())
    return f"Appended to {ctx.rel(full)} (now {total} lines)"


def edit_file(ctx: ToolContext, a: dict) -> str:
    full = ctx.resolve(a["path"])
    if not full.is_file():
        raise ToolError(f"File not found: {a['path']}")
    old_s, new_s = a["old"], a["new"]
    if not old_s:
        raise ToolError("'old' must be non-empty text to replace.")
    text = _read_exact(full)
    if "\r\n" in text and "\r\n" not in old_s:        # models send LF; keep the file's CRLF endings
        old_s, new_s = old_s.replace("\n", "\r\n"), new_s.replace("\n", "\r\n")
    count = text.count(old_s)
    if count == 0:
        raise ToolError("'old' text not found. Re-read the file and copy the exact text, including whitespace.")
    replace_all = bool(a.get("replace_all", False))
    if count > 1 and not replace_all:
        raise ToolError(f"'old' matches {count} places. Add more context or set replace_all=true.")
    updated = text.replace(old_s, new_s) if replace_all else text.replace(old_s, new_s, 1)
    diff = make_diff(text, updated, ctx.rel(full))
    if not ctx.ask("edit", f"Edit {ctx.rel(full)}", diff):
        raise ToolError("User declined the file change.")
    bak = ctx.backup(full)
    full.write_bytes(updated.encode("utf-8"))
    return f"Edited {ctx.rel(full)} ({count if replace_all else 1} replacement(s)); backup: {bak.name if bak else 'none'}\n{_shown_diff(full, diff)}"


def list_dir(ctx: ToolContext, a: dict) -> str:
    full = ctx.resolve(a.get("path", "."))
    if not full.is_dir():
        raise ToolError(f"Not a directory: {a.get('path', '.')}")
    depth = min(int(a.get("depth", 1)), 4)
    out: list[str] = []

    def walk(d, level):
        try:
            entries = sorted(d.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            return
        for e in entries:
            if e.name in SKIP_DIRS:
                continue
            out.append("  " * level + e.name + ("/" if e.is_dir() else ""))
            if e.is_dir() and level + 1 < depth and len(out) < 400:
                walk(e, level + 1)

    walk(full, 0)
    return f"{ctx.rel(full)}/\n" + ("\n".join(out) if out else "(empty)")


def make_dir(ctx: ToolContext, a: dict) -> str:
    full = ctx.resolve(a["path"])
    full.mkdir(parents=True, exist_ok=True)
    return f"Created directory {ctx.rel(full)}"


def delete_path(ctx: ToolContext, a: dict) -> str:
    full = ctx.resolve(a["path"])
    if full == ctx.root.resolve():
        raise ToolError("Refusing to delete the project root.")
    if not full.exists():
        raise ToolError(f"Not found: {a['path']}")
    kind = "directory (recursive)" if full.is_dir() else "file"
    if not ctx.ask("destructive", f"Delete {kind} {ctx.rel(full)}", ""):
        raise ToolError("User declined the deletion.")
    if full.is_dir():
        # Back up directory contents as a zip-less copy so deletion is recoverable.
        ctx.backup_dir.mkdir(parents=True, exist_ok=True)
        stem = f"deleted-{ctx.rel(full).replace('/', '__')}"
        dest, n = ctx.backup_dir / stem, 1
        while dest.exists():                       # never overwrite an earlier backup
            dest, n = ctx.backup_dir / f"{stem}-{n}", n + 1
        shutil.copytree(full, dest, symlinks=True, ignore_dangling_symlinks=True)
        shutil.rmtree(full)
        return f"Deleted directory {ctx.rel(full)} (copy kept at {dest})"
    bak = ctx.backup(full)
    full.unlink()
    return f"Deleted {ctx.rel(full)} (backup: {bak.name if bak else 'none'})"


def move_path(ctx: ToolContext, a: dict) -> str:
    src, dst = ctx.resolve(a["src"]), ctx.resolve(a["dst"])
    if not src.exists():
        raise ToolError(f"Not found: {a['src']}")
    if dst.exists():
        if not ctx.ask("destructive", f"Move {ctx.rel(src)} over existing {ctx.rel(dst)}", ""):
            raise ToolError("User declined.")
        ctx.backup(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return f"Moved {ctx.rel(src)} -> {ctx.rel(dst)}"


def search_files(ctx: ToolContext, a: dict) -> str:
    pattern = a["pattern"]
    try:
        rx = re.compile(pattern, 0 if a.get("case_sensitive") else re.IGNORECASE)
    except re.error as e:
        raise ToolError(f"Invalid regex: {e}")
    base = ctx.resolve(a.get("path", "."))
    glob = a.get("glob", "*")
    hits: list[str] = []
    for dirpath, dirnames, files in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in files:
            if not fnmatch.fnmatch(fn, glob):
                continue
            fp = os.path.join(dirpath, fn)
            p = Path(fp)
            if is_secret_file(p) or is_env_file(p):
                continue
            root = ctx.root.resolve()
            if p.is_symlink() and root not in p.resolve().parents:   # never read through a link out of the project
                continue
            try:
                if os.path.getsize(fp) > 1_000_000:
                    continue
                with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                    for n, line in enumerate(fh, 1):
                        if rx.search(line):
                            rel = os.path.relpath(fp, ctx.root.resolve())
                            hits.append(f"{rel}:{n}: {line.rstrip()[:200]}")
                            if len(hits) >= 100:
                                return "\n".join(hits) + "\n... (limited to 100 matches)"
            except OSError:
                continue
    return "\n".join(hits) if hits else "No matches."


TOOLS = [
    Tool("read_file", "Read a text file with line numbers.",
         {"path": "str", "start_line": "int, optional", "end_line": "int, optional"}, read_file, "files"),
    Tool("write_file", "Create or fully overwrite a file (shows diff + backup when overwriting).",
         {"path": "str", "content": "str"}, write_file, "files"),
    Tool("append_file", "Append text to the end of a file (creates it if missing). Use to write large files in several parts.",
         {"path": "str", "content": "str"}, append_file, "files"),
    Tool("edit_file", "Replace exact text in a file. Preferred for small changes.",
         {"path": "str", "old": "str exact text", "new": "str", "replace_all": "bool, optional"}, edit_file, "files"),
    Tool("list_dir", "List directory contents.", {"path": "str, default '.'", "depth": "int 1-4, optional"},
         list_dir, "files"),
    Tool("make_dir", "Create a directory (with parents).", {"path": "str"}, make_dir, "files"),
    Tool("delete_path", "Delete a file or directory (always asks the user).", {"path": "str"}, delete_path, "files"),
    Tool("move_path", "Move or rename a file/directory.", {"src": "str", "dst": "str"}, move_path, "files"),
    Tool("search_files", "Regex search across project files.",
         {"pattern": "str regex", "path": "str, optional", "glob": "str filename glob, optional"},
         search_files, "files"),
]
