"""Conversation memory: persists messages and builds a size-bounded LLM context."""
from __future__ import annotations

from database.db import Database

CONTEXT_CHAR_BUDGET = 60_000


class SessionMemory:
    def __init__(self, db: Database, session_id: int):
        self.db = db
        self.session_id = session_id

    def add(self, role: str, content: str) -> None:
        self.db.add_message(self.session_id, role, content)

    def all(self) -> list[dict]:
        return [{"role": m["role"], "content": m["content"]} for m in self.db.get_messages(self.session_id)]

    def context(self, budget: int = CONTEXT_CHAR_BUDGET) -> list[dict]:
        """Return messages that fit the budget, always keeping the first user message.

        Oldest messages are dropped first; very large old tool results are shortened.
        """
        msgs = self.all()
        if not msgs:
            return msgs
        total = sum(len(m["content"]) for m in msgs)
        if total <= budget:
            return msgs
        # Pass 1: shorten big old messages (all but last 6).
        shortened = []
        for i, m in enumerate(msgs):
            if i < len(msgs) - 6 and len(m["content"]) > 1500:
                m = {"role": m["role"], "content": m["content"][:700] + "\n...[shortened]...\n" + m["content"][-500:]}
            shortened.append(m)
        msgs = shortened
        total = sum(len(m["content"]) for m in msgs)
        # Pass 2: drop oldest middle messages.
        first, rest = msgs[0], msgs[1:]
        while rest and total > budget and len(rest) > 4:
            total -= len(rest[0]["content"])
            rest.pop(0)
        note = {"role": "user", "content": "[Earlier conversation was trimmed to fit the context window.]"}
        out = [first, note] + rest
        # Roles must alternate cleanly for some providers; merge adjacent same-role messages.
        merged: list[dict] = []
        for m in out:
            if merged and merged[-1]["role"] == m["role"]:
                merged[-1] = {"role": m["role"], "content": merged[-1]["content"] + "\n\n" + m["content"]}
            else:
                merged.append(dict(m))
        return merged
