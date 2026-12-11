#!/usr/bin/env python3
"""CodeDroid — Termux AI coding agent.  Build. Execute. Evolve.

Launch:  python codedroid.py
"""
from __future__ import annotations

import argparse
import os
import sys

MIN_PY = (3, 9)


def _check_environment() -> None:
    if sys.version_info < MIN_PY:
        sys.exit(f"CodeDroid needs Python {MIN_PY[0]}.{MIN_PY[1]}+ (found {sys.version.split()[0]}).")
    missing = []
    for mod, pkg in (("rich", "rich"), ("prompt_toolkit", "prompt_toolkit"), ("requests", "requests")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        sys.exit("Missing Python packages: " + ", ".join(missing) +
                 "\nInstall them with:  pip install -r requirements.txt   (or run ./install.sh)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="codedroid", description="CodeDroid — Termux AI coding agent")
    ap.add_argument("--version", action="store_true", help="print version and exit")
    ap.add_argument("--no-anim", action="store_true", help="disable boot animation")
    ap.add_argument("--home", help="data directory (default ~/.codedroid)")
    ap.add_argument("--projects", help="projects directory (default ~/codedroid-projects)")
    ap.add_argument("--hard-reset", action="store_true", help="wipe ALL CodeDroid data (settings, keys, memory, projects) and exit")
    ap.add_argument("--init-db", action="store_true", help="initialise the database and exit")
    args = ap.parse_args(argv)

    if args.home:
        os.environ["CODEDROID_HOME"] = args.home
    if args.projects:
        os.environ["CODEDROID_PROJECTS"] = args.projects

    _check_environment()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    from config import settings as cfg
    from database.db import Database

    if args.version:
        print(f"{cfg.APP_NAME} {cfg.VERSION}")
        return 0

    if args.hard_reset:
        from config import reset as reset_mod
        targets = reset_mod.plan()
        print("This will PERMANENTLY delete:")
        for t in targets:
            print(f"  - {t.label}: {t.path}  ({t.files} files, {reset_mod.human_size(t.size)})"
                  + (f"  [SKIPPED: {t.problem}]" if t.problem else ""))
        if input("Type RESET to confirm: ").strip() != "RESET":
            print("Cancelled.")
            return 1
        rep = reset_mod.hard_reset(targets)
        for d in rep.deleted:
            print("deleted", d)
        for e in rep.errors:
            print("error:", e)
        print("Reset complete." if not rep.errors else "Reset finished with errors.")
        return 0

    cfg.load_env()
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    db = Database(cfg.DB_PATH)
    if args.init_db:
        print(f"Database ready at {cfg.DB_PATH}")
        return 0

    from interface.app import CodeDroidApp
    app = CodeDroidApp(db, boot_animation=not args.no_anim)
    try:
        app.run()
    except (KeyboardInterrupt, EOFError):
        print("\nBye.")
    finally:
        app.db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
