"""Parses tool calls from model output and executes them."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from tools.base import ToolContext, ToolRegistry, ToolResult

_OPEN = r"```[ \t]*(?:tool|json tool|tool_call)[ \t]*\r?\n"
FENCE_OPEN = re.compile(_OPEN, re.I)
# body, then a closing fence that sits on its own line
FENCE_RE = re.compile(_OPEN + r"(.*?)\r?\n[ \t]*```[ \t]*(?=\r?\n|$)", re.S | re.I)
CLOSING = re.compile(r"\n[ \t]*```[ \t]*(?:\r?\n|$)")
RAW_CALL_RE = re.compile(r'\{\s*"(?:tool|name)"\s*:')
THINK_RE = re.compile(r"<think(?:ing)?>(.*?)</think(?:ing)?>", re.S | re.I)
THINK_OPEN_RE = re.compile(r"<think(?:ing)?>", re.I)


@dataclass
class ToolCall:
    name: str
    args: dict


def is_truncated(text: str) -> bool:
    """True when the reply ends inside an unfinished ```tool block (output limit hit)."""
    opens = list(FENCE_OPEN.finditer(text))
    if not opens:
        return False
    tail = text[opens[-1].end() - 1:]
    return CLOSING.search(tail) is None


def strip_tool_blocks(text: str) -> str:
    """Remove tool blocks (finished or cut off) so only the prose is shown to the user."""
    text = FENCE_RE.sub("", text)
    m = FENCE_OPEN.search(text)
    if m:
        text = text[:m.start()]
    return text.strip()


def split_think(text: str) -> tuple[str, str]:
    """Separate <think>…</think> reasoning from the visible answer -> (reasoning, content)."""
    parts = [m.strip() for m in THINK_RE.findall(text)]
    content = THINK_RE.sub("", text)
    m = THINK_OPEN_RE.search(content)
    if m:  # opened but never closed (still streaming / cut off)
        parts.append(content[m.end():].strip())
        content = content[:m.start()]
    else:
        close = re.search(r"</think(?:ing)?>", content, re.I)  # closing tag only (opener was omitted)
        if close:
            parts.append(content[:close.start()].strip())
            content = content[close.end():]
    return "\n".join(p for p in parts if p).strip(), content.strip()


def _load_objects(raw: str) -> tuple[list, str]:
    """Decode one or more JSON values from a block. Returns (values, leftover_error)."""
    dec = json.JSONDecoder(strict=False)  # strict=False tolerates raw newlines inside strings
    i, n = 0, len(raw)
    first = min([x for x in (raw.find("{"), raw.find("[")) if x != -1], default=-1)
    if first == -1:
        raise ValueError("no JSON object found")
    i = first
    objs: list = []
    while i < n:
        while i < n and raw[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        try:
            obj, end = dec.raw_decode(raw, i)
        except ValueError as e:
            if objs:
                return objs, f"Ignored invalid JSON after the first {len(objs)} call(s): {e}"
            raise
        objs.append(obj)
        i = end
    return objs, ""


def _to_calls(objs: list, errors: list[str]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    flat: list = []
    for o in objs:
        flat.extend(o if isinstance(o, list) else [o])
    for o in flat:
        if not isinstance(o, dict):
            errors.append("Tool block must contain JSON objects with 'tool' and 'args'.")
            continue
        name = o.get("tool") or o.get("name")
        args = o.get("args", o.get("arguments", {})) or {}
        if not name:
            errors.append("Tool block is missing the 'tool' field.")
            continue
        calls.append(ToolCall(str(name), args if isinstance(args, dict) else {}))
    return calls


def parse_tool_calls(text: str) -> tuple[list[ToolCall], list[str]]:
    """Return (calls, parse_errors).

    Fenced ```tool blocks are the protocol. A block may hold several JSON objects (one per
    line). If the model forgot the fence entirely, bare {"tool": ...} objects are accepted.
    """
    calls: list[ToolCall] = []
    errors: list[str] = []
    consumed = 0
    for m in FENCE_RE.finditer(text):
        if m.start() < consumed:
            continue
        body = m.group(1)
        # A ``` line inside a JSON string (e.g. writing a README) must not end the block early:
        # decode from the opening brace first and only then look for the closing fence.
        brace = text.find("{", m.start())
        if brace != -1 and not text[m.start():brace].split("\n", 1)[1].strip():
            try:
                obj, end = json.JSONDecoder(strict=False).raw_decode(text, brace)
            except ValueError:
                pass
            else:
                if end > m.end(1) and re.match(r"\s*```", text[end:]):
                    calls.extend(_to_calls([obj], errors))
                    consumed = end
                    continue
        try:
            objs, leftover = _load_objects(body)
        except ValueError as e:
            errors.append(f"Invalid JSON in tool block ({e}). Block started: {body.strip()[:80]!r}")
            continue
        if leftover:
            errors.append(leftover)
        calls.extend(_to_calls(objs, errors))
    if not calls and not errors and not FENCE_OPEN.search(text) and "```" not in text:
        dec = json.JSONDecoder(strict=False)
        pos = 0
        for m in RAW_CALL_RE.finditer(text):
            if m.start() < pos:
                continue
            try:
                obj, end = dec.raw_decode(text, m.start())
            except ValueError:
                continue
            pos = end
            calls.extend(_to_calls([obj], errors))
    return calls, errors


class Executor:
    def __init__(self, registry: ToolRegistry, ctx: ToolContext):
        self.registry = registry
        self.ctx = ctx

    def run(self, call: ToolCall) -> ToolResult:
        return self.registry.execute(self.ctx, call.name, call.args)
