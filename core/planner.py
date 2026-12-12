"""Task planner: asks the model to break a request into ordered subtasks."""
from __future__ import annotations

import json
import re

PLAN_PROMPT = """You are the planning module of a coding agent running in Android Termux.
Split the request into the FEWEST subtasks that are each worth tracking (1-6). A small change is ONE subtask.
Do not make separate subtasks for reading, understanding or reporting.
Reply with ONLY a JSON array, no commentary. Each item:
{{"task": "what to build or change", "acceptance": "observable result that proves it is done",
  "files": ["paths expected to be created or changed"], "verify": "command or check, or empty",
  "depends_on": [1-based numbers of earlier items]}}

Project context:
{context}

Request: {request}"""


def normalize_task(d) -> dict | None:
    if isinstance(d, str):
        return {"title": d.strip()} if d.strip() else None
    if not isinstance(d, dict):
        return None
    title = d.get("task") or d.get("title") or d.get("step") or d.get("description")
    if not title or not str(title).strip():
        return None
    out: dict = {"title": str(title).strip()[:300]}
    for key in ("acceptance", "verify"):
        if d.get(key):
            out[key] = str(d[key])[:300]
    if isinstance(d.get("files"), list):
        out["files"] = [str(f) for f in d["files"] if f][:12]
    if isinstance(d.get("depends_on"), list):
        out["depends_on"] = [int(n) for n in d["depends_on"] if str(n).isdigit()][:8]
    return out


def parse_plan_items(text: str) -> list[dict]:
    """Structured subtasks from model output; tolerant of fences, prose and plain string lists."""
    if not text:
        return []
    cleaned = re.sub(r"```(?:json)?", "", text)
    start = cleaned.find("[")
    while start != -1:
        try:
            data, _ = json.JSONDecoder(strict=False).raw_decode(cleaned, start)
        except ValueError:
            data = None
        if isinstance(data, list):
            items = [t for t in (normalize_task(d) for d in data) if t]
            if items:
                return items[:10]
        start = cleaned.find("[", start + 1)
    # Fallback: numbered / bulleted lines
    items = []
    for line in cleaned.splitlines():
        mm = re.match(r"\s*(?:\d+[.)]|[-*])\s+(.*\S)", line)
        if mm:
            items.append({"title": mm.group(1).strip()})
    return items[:10]


def parse_plan(text: str) -> list[str]:
    """Just the subtask titles."""
    return [t["title"] for t in parse_plan_items(text)]


class Planner:
    def __init__(self, provider, model: str):
        self.provider = provider
        self.model = model

    def plan(self, request: str, context: str = "") -> list[dict]:
        prompt = PLAN_PROMPT.format(context=context or "(empty project)", request=request)
        text = self.provider.chat([{"role": "user", "content": prompt}], self.model,
                                  stream=False, temperature=0.1, max_tokens=1500)
        return parse_plan_items(text) or [{"title": request.strip()[:200]}]
