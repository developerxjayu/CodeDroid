"""Look up things that were trimmed from the context: a plain keyword search over this session."""
from __future__ import annotations

import re

from .base import Tool, ToolContext, ToolError

MAX_HITS = 5


def search_history(ctx: ToolContext, a: dict) -> str:
    words = [w for w in re.findall(r"[\w./-]+", str(a["query"]).lower()) if len(w) > 1]
    if not words:
        raise ToolError("Give one or more words to look for.")
    if ctx.history is None:
        return "No earlier history is available."
    scored = []
    for i, text in enumerate(ctx.history()):
        low = text.lower()
        score = sum(w in low for w in words)
        if score:
            scored.append((score, i, text))
    hits = []
    for _, i, text in sorted(scored, key=lambda s: (s[0], s[1]), reverse=True)[:MAX_HITS]:
        low = text.lower()
        at = min((p for p in (low.find(w) for w in words) if p >= 0), default=0)
        hits.append(f"[message {i + 1}] " + text[max(at - 200, 0):at + 700].strip())
    return "\n\n".join(hits) or "Nothing in this session matches."


TOOLS = [Tool("search_history", "Search earlier messages and tool results of this session that are no longer "
              "visible to you.", {"query": "words to look for"}, search_history)]
