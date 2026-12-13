"""Builds what is sent to the model from the stored history, within a token budget.

The history is grouped into units (a model reply plus the results of its tool calls) so trimming
never separates a tool call from its result. Old tool results are collapsed to one line only when
space runs out; recent file contents stay whole.
"""
from __future__ import annotations

import json
import re

from tools.security import OMITTED

# Context windows by model name (tokens). First match wins; unknown models get a careful default.
_WINDOWS = [
    (r"gemini", 1_000_000), (r"llama-3\.[123]|llama-4", 128_000), (r"nemotron", 128_000),
    (r"qwen2\.5-coder-32b", 32_000), (r"qwen3|kimi|glm|deepseek|gpt-oss", 128_000),
    (r"mistral-large|devstral|codestral", 128_000),
]
DEFAULT_WINDOW = 32_000
MAX_HISTORY_TOKENS = 48_000      # cost ceiling: large windows are not filled just because they exist
MIN_HISTORY_TOKENS = 4_000
CHARS_PER_TOKEN = 3.5            # conservative for code


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 4


def context_window(model: str) -> int:
    for pattern, size in _WINDOWS:
        if re.search(pattern, model, re.I):
            return size
    return DEFAULT_WINDOW


def history_budget(model: str, system_tokens: int, max_reply: int, setting: int = 0, shrink: int = 0) -> int:
    window = context_window(model)
    reserve = min(max_reply or 4096, window // 4)
    room = window - reserve - system_tokens - 1000
    budget = min(room, setting or MAX_HISTORY_TOKENS)
    return max(MIN_HISTORY_TOKENS, budget >> shrink)


def message_tokens(m: dict) -> int:
    n = estimate_tokens(m.get("content") or "")
    for c in m.get("tool_calls") or []:
        n += estimate_tokens(json.dumps(c.get("args", {}), default=str)) + 8
    return n


def _is_result(m: dict) -> bool:
    return m["role"] == "tool" or bool((m.get("meta") or {}).get("tool_result"))


def units(messages: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    for m in messages:
        if out and _is_result(m) and out[-1][0]["role"] == "assistant":
            out[-1].append(m)
        else:
            out.append([m])
    return out


def _stub(m: dict) -> dict:
    content = m.get("content") or ""
    if len(content) <= 600:
        return m
    reads = (m.get("meta") or {}).get("reads") or []
    if reads:
        what = ", ".join(f"{r['path']} lines {r['start']}-{r['end']}" for r in reads)
        short = f"[Old result dropped to save space: you read {what}. Read again only if you need the text.]"
    else:
        short = content[:300] + "\n[...old output shortened to save space...]\n" + content[-200:]
    meta = dict(m.get("meta") or {}, reads=[])
    return dict(m, content=short, meta=meta)


def _shrink_calls(m: dict) -> dict:
    """Old write_file bodies are already on disk; do not keep resending them."""
    calls = m.get("tool_calls")
    if calls:
        slim = []
        for c in calls:
            args = {k: (v[:200] + " " + OMITTED if isinstance(v, str) and len(v) > 600 else v)
                    for k, v in c.get("args", {}).items()}
            slim.append(dict(c, args=args))
        return dict(m, tool_calls=slim)
    content = m.get("content") or ""
    if m["role"] == "assistant" and len(content) > 1200 and "```" in content:
        return dict(m, content=content[:400] + f"\n{OMITTED}\n" + content[-200:])
    return m


class ContextManager:
    def __init__(self, budget_tokens: int):
        self.budget = budget_tokens

    def build(self, messages: list[dict], facts: str = "") -> list[dict]:
        if not messages:
            return []
        groups = units(messages)
        total = sum(message_tokens(m) for m in messages)
        if total <= self.budget:
            return list(messages)
        # 1) Collapse old results and old file bodies, oldest first; keep the last two units whole.
        for i in range(max(len(groups) - 2, 0)):
            if total <= self.budget:
                break
            slim = [(_stub(m) if _is_result(m) else _shrink_calls(m)) for m in groups[i]]
            total -= sum(map(message_tokens, groups[i])) - sum(map(message_tokens, slim))
            groups[i] = slim
        # 2) Drop whole old units. The first request and the latest one from the user are pinned.
        def is_request(g):
            m = g[0]
            return m["role"] == "user" and not _is_result(m) and not (m.get("meta") or {}).get("nudge")

        requests = [i for i, g in enumerate(groups) if is_request(g)]
        acted = [i for i, g in enumerate(groups) if g[0]["role"] == "assistant"]
        latest = acted[-1] if acted else len(groups) - 1          # newest reply, its results, and anything after
        pinned = {0, *range(latest, len(groups))} | ({requests[-1]} if requests else set())
        dropped = set()
        for i in range(1, len(groups)):
            if total <= self.budget:
                break
            if i not in pinned:
                dropped.add(i)
                total -= sum(map(message_tokens, groups[i]))
        kept = [g for i, g in enumerate(groups) if i not in dropped]
        # 3) A single unit larger than the budget still has to be shortened.
        if total > self.budget and len(kept) > 1:
            j = next((i for i in range(len(kept) - 1, -1, -1) if len(kept[i]) > 1), None)
            if j is not None:            # keep as many results whole as fit; shorten from the end, never the first
                group = list(kept[j])
                for i in range(len(group) - 1, 1, -1):
                    if total <= self.budget:
                        break
                    if _is_result(group[i]):
                        slim = _stub(group[i])
                        total -= message_tokens(group[i]) - message_tokens(slim)
                        group[i] = slim
                kept[j] = group
        out = [m for g in kept for m in g]
        if dropped:
            note = "[Earlier conversation was trimmed to fit the context window.]"
            if facts:
                note += "\nWhat has happened so far:\n" + facts
            cut = len(kept[0])
            out.insert(cut, {"role": "user", "content": note, "meta": {"nudge": True}})
        return out


def visible_reads(context: list[dict]):
    for m in context:
        yield from (m.get("meta") or {}).get("reads") or []


def covers(context: list[dict], want: dict) -> bool:
    """Is this exact version of these lines still in front of the model?"""
    return any(r["path"] == want["path"] and r["sha"] == want["sha"]
               and r["start"] <= want["start"] and r["end"] >= want["end"] for r in visible_reads(context))
