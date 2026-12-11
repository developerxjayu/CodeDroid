"""Task planner: asks the model to break a request into ordered subtasks."""
from __future__ import annotations

import json
import re

from providers.base import ProviderError

PLAN_PROMPT = """You are the planning module of a coding agent running in Android Termux.
Break the user's request into a short ordered list of concrete subtasks (2-8 items).
For a trivial request, return a single subtask.
Reply with ONLY a JSON array of strings, no commentary.

Project context:
{context}

Request: {request}"""


def parse_plan(text: str) -> list[str]:
    """Extract a list of subtask strings from model output; tolerant of fences and prose."""
    if not text:
        return []
    cleaned = re.sub(r"```(?:json)?", "", text)
    m = re.search(r"\[.*\]", cleaned, re.S)
    if m:
        try:
            data = json.loads(m.group(0), strict=False)
            items = []
            for d in data:
                if isinstance(d, str):
                    items.append(d.strip())
                elif isinstance(d, dict):
                    t = d.get("task") or d.get("title") or d.get("step") or d.get("description")
                    if t:
                        items.append(str(t).strip())
            return [i for i in items if i][:10]
        except ValueError:
            pass
    # Fallback: numbered / bulleted lines
    items = []
    for line in cleaned.splitlines():
        mm = re.match(r"\s*(?:\d+[.)]|[-*])\s+(.*\S)", line)
        if mm:
            items.append(mm.group(1).strip())
    return items[:10]


class Planner:
    def __init__(self, provider, model: str):
        self.provider = provider
        self.model = model

    def plan(self, request: str, context: str = "") -> list[str]:
        prompt = PLAN_PROMPT.format(context=context or "(empty project)", request=request)
        try:
            text = self.provider.chat([{"role": "user", "content": prompt}], self.model,
                                      stream=False, temperature=0.1, max_tokens=1500)
        except ProviderError:
            raise
        tasks = parse_plan(text)
        return tasks or [request.strip()[:200]]
