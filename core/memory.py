"""Conversation memory: persists messages (including structured tool calls) and builds the LLM context."""
from __future__ import annotations

import json

from database.db import Database

from .context import ContextManager, MAX_HISTORY_TOKENS

INTERRUPTED = ("Not finished: the run was interrupted before this call reported a result. It may or may not have "
               "taken effect. Check the current state before repeating it.")


class SessionMemory:
    def __init__(self, db: Database, session_id: int):
        self.db = db
        self.session_id = session_id

    def add(self, role: str, content: str, **extra) -> None:
        """extra: tool_calls, tool_call_id, name, meta."""
        self.db.add_message(self.session_id, role, content, extra or None)

    def all(self) -> list[dict]:
        out = []
        for m in self.db.get_messages(self.session_id):
            out.append({"role": m["role"], "content": m["content"], **(m.get("extra") or {})})
        return out

    def repaired(self) -> list[dict]:
        """Every tool call must have a result, or providers reject the history."""
        out: list[dict] = []
        pending: list[dict] = []

        def close():
            for c in pending:
                out.append({"role": "tool", "content": INTERRUPTED, "tool_call_id": c["id"], "name": c["name"]})
            pending.clear()

        for m in self.all():
            if m["role"] == "tool":
                match = next((c for c in pending if c["id"] == m.get("tool_call_id")), None)
                if match is None:
                    continue
                pending.remove(match)
            else:
                close()
                pending.extend(m.get("tool_calls") or [])
            out.append(m)
        close()
        return out

    def context(self, budget_tokens: int = MAX_HISTORY_TOKENS, facts: str = "") -> list[dict]:
        return ContextManager(budget_tokens).build(self.repaired(), facts)


def flatten(messages: list[dict], native: bool) -> list[dict]:
    """Provider-ready messages. Text mode turns structured calls/results into plain text."""
    out: list[dict] = []
    for m in messages:
        role, content, calls = m["role"], m["content"], m.get("tool_calls")
        if native and (role == "tool" or calls):
            out.append({k: m[k] for k in ("role", "content", "tool_calls", "tool_call_id", "name") if k in m})
            continue
        if role == "tool":
            role, content = "user", f"Tool `{m.get('name')}` result:\n{content}"
        elif calls:
            blocks = "\n".join("```tool\n" + json.dumps({"tool": c["name"], "args": c["args"]}) + "\n```"
                               for c in calls)
            content = f"{content}\n{blocks}".strip()
        # Roles must alternate cleanly for some providers; merge adjacent same-role messages.
        if out and out[-1]["role"] == role and role != "tool" and not out[-1].get("tool_calls"):
            out[-1] = {"role": role, "content": out[-1]["content"] + "\n\n" + content}
        else:
            out.append({"role": role, "content": content})
    return out
