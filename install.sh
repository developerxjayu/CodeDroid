#!/data/data/com.termux/files/usr/bin/env bash
# CodeDroid installer for Termux (no root needed). Also works on ordinary Linux.
set -euo pipefail

cd "$(dirname "$0")"
C='\033[1;36m'; M='\033[1;35m'; G='\033[1;32m'; Y='\033[1;33m'; R='\033[1;31m'; N='\033[0m'
say()  { printf "${C}◈${N} %s\n" "$*"; }
ok()   { printf "${G}✔${N} %s\n" "$*"; }
warn() { printf "${Y}⚠${N} %s\n" "$*"; }
die()  { printf "${R}✘ %s${N}\n" "$*" >&2; exit 1; }

printf "${M}CodeDroid installer${N} — Build. Execute. Evolve.\n\n"

IS_TERMUX=0
if [ -n "${TERMUX_VERSION:-}" ] || [ -d /data/data/com.termux ]; then IS_TERMUX=1; fi

if [ "$IS_TERMUX" = 1 ]; then
  say "Termux detected. Installing system packages…"
  pkg update -y || warn "pkg update failed; continuing"
  pkg install -y python git || die "Could not install python/git"
  # Optional toolchains the agent can use; failures are not fatal.
  for p in nodejs clang make; do
    pkg install -y "$p" >/dev/null 2>&1 && ok "installed $p" || warn "skipped $p"
  done
else
  warn "Not running in Termux — skipping pkg. Needs python3 and git on PATH."
fi

command -v python3 >/dev/null 2>&1 || die "python3 not found"
PY=python3
$PY -c 'import sys; sys.exit(0 if sys.version_info >= (3,9) else 1)' || die "Python 3.9+ required"

say "Installing Python dependencies…"
PIP_FLAGS=""
if $PY -m pip install --help 2>/dev/null | grep -q -- "--break-system-packages" && [ "$IS_TERMUX" = 0 ]; then
  PIP_FLAGS="--break-system-packages"
fi
$PY -m pip install --upgrade pip $PIP_FLAGS >/dev/null 2>&1 || true
$PY -m pip install -r requirements.txt $PIP_FLAGS || die "pip install failed"
ok "Dependencies installed"

if [ ! -f .env ]; then
  cp .env.example .env
  chmod 600 .env 2>/dev/null || true
  ok "Created .env from .env.example — add your API keys (or use Settings → API keys in the app)"
else
  ok ".env already exists"
fi

say "Initialising database…"
$PY codedroid.py --init-db || die "Database initialisation failed"

# Convenience launcher
if [ "$IS_TERMUX" = 1 ]; then
  BIN="$PREFIX/bin/codedroid"
  printf '#!/data/data/com.termux/files/usr/bin/sh\ncd "%s" && exec python codedroid.py "$@"\n' "$(pwd)" > "$BIN"
  chmod +x "$BIN" && ok "Launcher installed: just type  codedroid"
fi

printf "\n${G}Done.${N} Start with:  ${M}python codedroid.py${N}\n"
