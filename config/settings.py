"""Settings and environment loading for CodeDroid.

API keys come only from environment variables or a local .env file and are
never written to the database, logs or the screen.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "CodeDroid"
VERSION = "1.0.0"
TAGLINE = "Build. Execute. Evolve."

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CODEDROID_HOME", Path.home() / ".codedroid"))
DB_PATH = DATA_DIR / "codedroid.db"
BACKUP_DIR = DATA_DIR / "backups"
PROJECTS_DIR = Path(os.environ.get("CODEDROID_PROJECTS", Path.home() / "codedroid-projects"))

KEY_NAMES = ("NVIDIA_API_KEY", "GEMINI_API_KEY", "TAVILY_API_KEY")

# How much care the agent puts into a task. Chosen per chat with `//` (default: Settings → Default effort).
EFFORT_LEVELS = {
    "low": "quick and direct: no planning step, minimal exploration, short replies",
    "medium": "balanced (default)",
    "high": "inspect first, handle edge cases, verify by running it",
    "max": "exhaustive: investigate, verify everything, review its own changes",
}
DEFAULT_EFFORT = "medium"


def normalize_effort(value: str | None) -> str | None:
    """'high' / 'HIGH' / 'h' (unique prefix) -> 'high'; anything else -> None."""
    v = (value or "").strip().lower()
    if v in EFFORT_LEVELS:
        return v
    hits = [k for k in EFFORT_LEVELS if v and k.startswith(v)]
    return hits[0] if len(hits) == 1 else None

DEFAULT_SETTINGS = {
    "provider": "nvidia",
    "model.nvidia": "meta/llama-3.1-70b-instruct",
    "model.gemini": "gemini-3.8-flash",
    "agent.max_steps": "0",            # 0 = unlimited
    "agent.max_tokens": "8192",        # max tokens the model may write per reply
    "agent.max_retries": "3",
    "agent.planning": "on",
    "agent.effort": DEFAULT_EFFORT,    # low | medium | high | max
    "agent.command_timeout": "120",
    "agent.tool_mode": "auto",         # auto | native | text
    "agent.context_tokens": "0",       # 0 = automatic (by model, at most 48k of history)
    "agent.max_minutes": "0",          # 0 = no time limit
    "agent.auto_approve": "off",       # off | edits | all (destructive always asks)
    "search.fallback": "duckduckgo",   # duckduckgo | none
    "ui.animations": "on",
    "ui.stream": "on",
    "ui.show_reasoning": "on",
    "ui.blocks": "collapsed",
    "ui.touch": "on",
}


def parse_env_file(path: Path) -> dict[str, str]:
    """Minimal .env parser (KEY=VALUE, # comments, optional quotes)."""
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key:
            out[key] = value
    return out


def load_env(extra_paths: list[Path] | None = None) -> None:
    """Load .env files into os.environ.

    Priority (highest first): real environment > ~/.codedroid/.env (written by the app's
    Settings screen) > ./.env > <app dir>/.env.  Empty values are ignored, so the blank
    template created by install.sh can never hide a key saved elsewhere.
    """
    paths = [DATA_DIR / ".env", Path.cwd() / ".env", BASE_DIR / ".env"] + (extra_paths or [])
    for p in paths:
        if p.is_file():
            for k, v in parse_env_file(p).items():
                if v and not os.environ.get(k):
                    os.environ[k] = v


def get_key(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def mask(secret: str | None) -> str:
    if not secret:
        return "not set"
    return "configured"


@dataclass
class Settings:
    """Typed view over the SQLite preferences table."""
    db: object  # database.db.Database

    def get(self, key: str) -> str:
        val = self.db.get_pref(key)
        return val if val is not None else DEFAULT_SETTINGS.get(key, "")

    def set(self, key: str, value: str) -> None:
        self.db.set_pref(key, str(value))

    def get_int(self, key: str, default: int = 0) -> int:
        try:
            return int(self.get(key))
        except (TypeError, ValueError):
            return default

    def is_on(self, key: str) -> bool:
        return self.get(key).lower() in ("on", "true", "1", "yes")

    def all(self) -> dict[str, str]:
        return {k: self.get(k) for k in DEFAULT_SETTINGS}


def save_key(name: str, value: str) -> Path:
    """Persist an API key to ~/.codedroid/.env (chmod 600) and export it for this process."""
    if name not in KEY_NAMES:
        raise ValueError(f"Unknown key name: {name}")
    value = value.strip()
    if "\n" in value or "\r" in value:
        raise ValueError("Key must be a single line.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    env_path = DATA_DIR / ".env"
    existing = parse_env_file(env_path) if env_path.exists() else {}
    existing[name] = value
    env_path.write_text("".join(f"{k}={v}\n" for k, v in existing.items()), encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass
    os.environ[name] = value
    return env_path
