"""Parses tool calls from model output and executes them."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from tools.base import ToolContext, ToolRegistry, ToolResult

FENCE_RE = re.compile(r"```(?:tool|json tool|tool_call)[ \t]*\n(.*?)```", re.S | re.I)


@dataclass
class ToolCall:
    name: str
    args: dict


def _loads(raw: str):
    raw = raw.strip()
    try:
        return json.loads(raw, strict=False)  # strict=False tolerates raw newlines inside strings
    except ValueError:
        # Try the outermost {...}
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e > s:
            return json.loads(raw[s:e + 1], strict=False)
        raise


def parse_tool_calls(text: str) -> tuple[list[ToolCall], list[str]]:
    """Return (calls, parse_errors). Only fenced ```tool blocks count as calls."""
    calls: list[ToolCall] = []
    errors: list[str] = []
    for m in FENCE_RE.finditer(text):
        body = m.group(1)
        try:
            obj = _loads(body)
        except ValueError as e:
            errors.append(f"Invalid JSON in tool block ({e}). Block started: {body.strip()[:80]!r}")
            continue
        if isinstance(obj, list):
            objs = obj
        else:
            objs = [obj]
        for o in objs:
            if not isinstance(o, dict):
                errors.append("Tool block must be a JSON object with 'tool' and 'args'.")
                continue
            name = o.get("tool") or o.get("name")
            args = o.get("args", o.get("arguments", {})) or {}
            if not name:
                errors.append("Tool block is missing the 'tool' field.")
                continue
            calls.append(ToolCall(str(name), args if isinstance(args, dict) else {}))
    return calls, errors


class Executor:
    def __init__(self, registry: ToolRegistry, ctx: ToolContext):
        self.registry = registry
        self.ctx = ctx

    def run(self, call: ToolCall) -> ToolResult:
        return self.registry.execute(self.ctx, call.name, call.args)
