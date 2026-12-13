"""Keeps credentials out of what is sent to AI providers."""
from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path

from config.settings import KEY_NAMES, parse_env_file

REDACTED = "[REDACTED-BY-CODEDROID]"
OMITTED = "...[content omitted from history by CodeDroid]"

# .env-style files: readable, but every value is masked (the model still sees the variable names).
ENV_GLOBS = (".env", ".env.*", "*.env")
ENV_TEMPLATES = (".env.example", ".env.sample", ".env.template", ".env.dist")
# Files that are credentials through and through: reading them always needs the user's approval.
SECRET_GLOBS = ("*.pem", "*.key", "*.p12", "*.pfx", "*.keystore", "*.jks", "id_rsa*", "id_ed25519*", "id_ecdsa*",
                ".netrc", ".npmrc", ".pypirc", ".git-credentials", "credentials.json", "secrets.json",
                "secrets.yml", "secrets.yaml", "service-account*.json")

_PATTERNS = [re.compile(p) for p in (
    r"nvapi-[A-Za-z0-9_\-]{16,}",
    r"AIza[0-9A-Za-z_\-]{30,}",
    r"tvly-[A-Za-z0-9_\-]{16,}",
    r"\bsk-[A-Za-z0-9_\-]{20,}",
    r"\bgh[pousr]_[A-Za-z0-9]{30,}",
    r"\bgithub_pat_[A-Za-z0-9_]{30,}",
    r"\bxox[abprs]-[A-Za-z0-9\-]{10,}",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"\b\d{8,10}:AA[A-Za-z0-9_\-]{30,}",              # Telegram bot token
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
)]
_PRIVATE_KEY_FLAGS = re.S
_PATTERNS[-1] = re.compile(_PATTERNS[-1].pattern, _PRIVATE_KEY_FLAGS)
_SECRET_WORDS = {"KEY", "APIKEY", "TOKEN", "SECRET", "PASS", "PASSWORD", "PASSWD", "PWD", "CREDENTIAL",
                 "CREDENTIALS", "DSN", "AUTH"}
_SETTING_WORDS = {"METHOD", "TYPE", "MODE", "ENABLED", "PATH", "FILE", "DIR", "NAME", "LENGTH", "EXPIRY", "TTL"}
_URL_PASSWORD = re.compile(r"://[^/\s:@]*:[^/\s@]+@")
_PLACEHOLDERS = {"password", "changeme", "change-me", "your-password", "your_password", "secretkey", "examplekey"}


def _is_secret_value(name: str, value: str) -> bool:
    if len(value) < 6 or value.lower() in _PLACEHOLDERS:
        return False
    if _URL_PASSWORD.search(value):
        return True
    words = [w for w in re.split(r"[_.\-]+", name.upper()) if w]
    return bool(words) and words[-1] not in _SETTING_WORDS and any(w in _SECRET_WORDS for w in words)


def _match(name: str, globs) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, g) for g in globs)


def is_env_file(path: Path) -> bool:
    return _match(path.name, ENV_GLOBS) and not _match(path.name, ENV_TEMPLATES)


def is_secret_file(path: Path) -> bool:
    return _match(path.name, SECRET_GLOBS)


def mask_env_text(text: str) -> str:
    out = []
    for line in text.splitlines():
        m = re.match(r"(\s*(?:export\s+)?[A-Za-z_][A-Za-z0-9_.]*\s*=)(.*)", line)
        if m and m.group(2).strip():
            out.append(m.group(1) + REDACTED)
        elif not line.strip() or line.lstrip().startswith("#") or (m and not m.group(2).strip()):
            out.append(line)
        else:
            out.append(REDACTED)          # continuation of a multi-line value
    return "\n".join(out)


class Redactor:
    """Removes known secret values and well-known token shapes from text."""

    def __init__(self, root: Path | None = None):
        self.root = root
        self._stamp: tuple | None = None
        self._values: list[str] = []

    def _known_values(self) -> list[str]:
        files = []
        if self.root is not None:
            try:
                files = sorted(p for p in Path(self.root).iterdir() if p.is_file() and is_env_file(p))
            except OSError:
                files = []
        stamp = tuple((str(p), p.stat().st_mtime_ns) for p in files) + tuple(os.environ.get(k, "") for k in KEY_NAMES)
        if stamp != self._stamp:
            values = {os.environ.get(k, "") for k in KEY_NAMES}
            for p in files:
                values.update(v for k, v in parse_env_file(p).items() if _is_secret_value(k, v))
            self._values = sorted((v for v in values if len(v) >= 6), key=len, reverse=True)
            self._stamp = stamp
        return self._values

    def __call__(self, text: str) -> str:
        for v in self._known_values():
            text = text.replace(v, REDACTED)
        for rx in _PATTERNS:
            text = rx.sub(REDACTED, text)
        return text
