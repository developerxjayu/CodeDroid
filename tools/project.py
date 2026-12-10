"""Project inspection tools."""
from __future__ import annotations

import os
from collections import Counter

from .base import Tool, ToolContext, ToolError
from .filesystem import SKIP_DIRS

LANGS = {".py": "Python", ".js": "JavaScript", ".ts": "TypeScript", ".jsx": "JavaScript", ".tsx": "TypeScript",
         ".java": "Java", ".kt": "Kotlin", ".c": "C", ".h": "C", ".cpp": "C++", ".cc": "C++", ".hpp": "C++",
         ".rs": "Rust", ".go": "Go", ".rb": "Ruby", ".php": "PHP", ".sh": "Shell", ".lua": "Lua",
         ".html": "HTML", ".css": "CSS", ".md": "Markdown", ".json": "JSON", ".yml": "YAML", ".yaml": "YAML",
         ".toml": "TOML", ".sql": "SQL", ".swift": "Swift", ".cs": "C#", ".pl": "Perl"}
KEY_FILES = ["README.md", "requirements.txt", "pyproject.toml", "setup.py", "package.json", "Cargo.toml",
             "go.mod", "Makefile", "CMakeLists.txt", "pom.xml", "Dockerfile", ".gitignore", ".env.example"]


def inspect_project(root, max_tree: int = 80) -> dict:
    langs: Counter = Counter()
    n_files = 0
    tree: list[str] = []
    for dirpath, dirnames, files in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        rel = os.path.relpath(dirpath, root)
        level = 0 if rel == "." else rel.count(os.sep) + 1
        if level <= 2 and rel != "." and len(tree) < max_tree:
            tree.append("  " * (level - 1) + os.path.basename(dirpath) + "/")
        for f in sorted(files):
            n_files += 1
            ext = os.path.splitext(f)[1].lower()
            if ext in LANGS:
                langs[LANGS[ext]] += 1
            if level <= 2 and len(tree) < max_tree:
                tree.append("  " * level + f)
    present = [k for k in KEY_FILES if (root / k).exists()]
    return {"files": n_files, "languages": dict(langs.most_common(6)), "key_files": present, "tree": tree}


def project_info(ctx: ToolContext, a: dict) -> str:
    if not ctx.root.is_dir():
        raise ToolError(f"Project directory does not exist: {ctx.root}")
    info = inspect_project(ctx.root)
    langs = ", ".join(f"{k} ({v})" for k, v in info["languages"].items()) or "none detected"
    keys = ", ".join(info["key_files"]) or "none"
    tree = "\n".join(info["tree"]) or "(empty project)"
    return (f"Project root: {ctx.root}\nFiles: {info['files']}\nLanguages: {langs}\n"
            f"Key files: {keys}\n\nStructure:\n{tree}")


def check_toolchain(ctx: ToolContext, a: dict) -> str:
    import shutil
    tools = ["python3", "pip", "node", "npm", "git", "gcc", "clang", "make", "cargo", "go", "java", "ruby", "php"]
    if a.get("name"):
        tools = [str(a["name"])]
    return "\n".join(f"{t}: {shutil.which(t) or 'not installed'}" for t in tools)


TOOLS = [
    Tool("project_info", "Summarise the project: languages, key files, directory tree.", {}, project_info, "project"),
    Tool("check_toolchain", "Check which compilers/runtimes are installed in Termux.",
         {"name": "str, optional specific binary"}, check_toolchain, "project"),
]
