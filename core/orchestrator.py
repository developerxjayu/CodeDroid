"""Autonomous agent loop: plan -> act -> observe -> fix, with limits."""
from __future__ import annotations

import hashlib
import json
import threading
import platform
import re
from collections import deque
from dataclasses import dataclass
from typing import Callable

from database.db import Database
from providers.base import AuthError, ProviderError, RateLimitError
from tools.base import ToolContext, ToolRegistry
from tools.project import inspect_project

from .executor import Executor, is_truncated, parse_tool_calls, split_think, strip_tool_blocks
from .memory import SessionMemory
from .planner import Planner

SYSTEM_PROMPT = """You are CodeDroid, an autonomous coding agent running inside Android Termux (no root).
Project directory: {root}
Environment: {env}

## Calling tools
Put each tool call in its own fenced block containing ONE JSON object:

```tool
{{"tool": "write_file", "args": {{"path": "app.py", "content": "print('hi')"}}}}
```

## Rules
- Chatting: if the user only greets you, thanks you or asks a question, answer in plain text.
  Do not use tools, do not call finish, and do not announce a plan for small talk.
- Before you act, write 1-3 plain sentences (outside tool blocks) saying what you will do and why, and put the
  tool block in that SAME reply. A reply that only says what you will do, with no tool block, does nothing.
- You may output several tool blocks in one reply; they run in order and you then receive the real output.
  Never invent tool output. Never describe a result you have not seen.
- Keep every tool call small: at most ~120 lines of file content per call. For a bigger file, create it with
  write_file and add the remaining parts with append_file in further calls. A reply that is cut off by the
  output limit runs nothing.
- Inspect before editing (project_info, list_dir, read_file). Prefer edit_file for small changes.
- After writing code, run it or its tests. If something fails, read the error, fix the cause, retry.
- run_command waits for the command to end and kills it at the timeout. For servers, bots or anything that keeps
  running, use start_process / stop_process / restart_process / list_processes / process_logs instead.
  If the user says "start/stop the X bot (or server)", call list_processes first, then start_process or stop_process.
- Do the work now instead of ending a reply with "next I will ...". Do not stop until the whole task is done.
- When everything is finished and verified, call finish with an honest summary of what was done and verified.
  If you are blocked, call finish and explain why.
- Use only installed toolchains (check_toolchain). Termux installs packages with `pkg install`.
- Valid JSON only: escape quotes and newlines (\\n) inside "content".

Pseudo-tools (no effect on disk):
- task_done: {{"index": <1-based subtask number>}} marks a planned subtask complete.
- finish: {{"summary": "..."}} ends the run.

Available tools:
{tools}

Current plan:
{plan}
"""

ACTION_WORDS = {
    "create", "build", "make", "write", "fix", "run", "install", "add", "edit", "delete", "remove", "implement",
    "debug", "test", "deploy", "start", "stop", "restart", "generate", "refactor", "update", "change", "setup",
    "set", "configure", "convert", "migrate", "rename", "move", "commit", "push", "clone", "download", "scrape",
    "develop", "code", "design", "launch", "execute", "compile", "optimize", "improve", "upgrade", "open", "read",
    "show", "list", "find", "search", "check", "analyze", "analyse", "review", "explain", "continue", "resume",
}
# These count as actions only when the message is longer than small talk.
SOFT_ACTIONS = {"explain", "show", "list", "find", "search", "check", "open", "read", "review"}


def is_conversational(text: str) -> bool:
    """Heuristic: greetings / thanks / short plain questions that need no plan and no tools."""
    t = text.strip().lower()
    if not t:
        return True
    if "\n" in t or "```" in t or ("/" in t and len(t) > 40):
        return False
    words = re.findall(r"[a-z0-9']+", t)
    hard = set(words) & (ACTION_WORDS - SOFT_ACTIONS)
    if hard:
        return False
    if len(words) <= 6:
        return not (set(words) & SOFT_ACTIONS) or t.endswith("?")
    return t.endswith("?") and len(words) <= 18 and not (set(words) & SOFT_ACTIONS)


_VERBS = (r"inspect|check|look|read|write|creat|build|run|install|set ?up|scaffold|implement|add|updat|fix|test|"
          r"verif|investigat|explor|examin|search|open|list|review|mak|start|begin|us|call|configur|edit|replac|"
          r"generat|document|continu|clon|download|fetch|find")
# "I'll inspect the project", "Let me check...", "Next I will run...": promises work instead of doing it.
_FUTURE = re.compile(
    r"\b(?:i['’]?ll|i will|let me|let['’]s|i['’]?m going to|i am going to|next,? i|now,? i|first,? i)\s+"
    r"(?:(?:now|first|also|then|next|just|start|begin|go ahead and|proceed to|try to)\s+)*(?:" + _VERBS + r")",
    re.I)
# "I'm inspecting the project now": same thing in the progressive.
_PROGRESSIVE = re.compile(
    r"\bi(?:['’]?m| am)\s+(?:now |first |currently )?(?:inspecting|checking|starting|building|creating|running|"
    r"looking|reading|writing|installing|setting up|investigating|exploring|examining|searching|reviewing|"
    r"implementing|adding|updating|fixing|testing|verifying|opening|listing|configuring|generating|continuing)\b",
    re.I)
_CLAIMS_DONE = re.compile(r"\b(done|complete|completed|finished|all set)\b", re.I)


def announces_action(text: str) -> bool:
    """True if the reply promises further work ("I'll inspect ...") rather than reporting it."""
    return bool(_FUTURE.search(text) or _PROGRESSIVE.search(text))


STALL_NUDGE = ("You replied without calling a tool or finish. If the whole task is complete and verified, "
               "call finish with a summary. Otherwise carry out the next step now with a tool call.")
STALL_NUDGE_HARD = (
    "You are describing what you will do instead of doing it, and nothing has run. Do NOT write plans or "
    "announcements. Reply with a tool block now, for example:\n\n"
    "```tool\n{\"tool\": \"project_info\", \"args\": {}}\n```\n\n"
    "Use whichever tool performs the next step. If you are truly finished or blocked, call finish.")


# Appended to the system prompt. "medium" adds nothing, so the default behaviour is unchanged.
EFFORT_PROMPTS = {
    "low": ("Effort: LOW. Be quick and direct. Do only what was asked, skip optional exploration and extras, "
            "and keep every reply short."),
    "medium": "",
    "high": ("Effort: HIGH. Read the relevant files before changing them, handle edge cases, and verify your work "
             "by running it (or its tests) before you finish."),
    "max": ("Effort: MAX. Be exhaustive. Investigate the project thoroughly, weigh alternatives, verify everything "
            "by actually running it, then review your own changes for bugs. Finish only when you are confident "
            "the result fully meets the request."),
}


@dataclass
class AgentConfig:
    effort: str = "medium"        # low | medium | high | max (see EFFORT_PROMPTS)
    max_steps: int = 0            # 0 = unlimited
    max_retries: int = 3          # consecutive failures tolerated before aborting
    max_tokens: int = 8192        # per-reply output limit sent to the provider
    planning: bool = True
    stream: bool = True
    detect_chat: bool = True      # skip planning for greetings / simple questions
    max_nudges: int = 2           # replies without a tool call tolerated in a row (at least max_retries are)
    loop_warn: int = 4            # identical successful calls in a row before a warning
    loop_abort: int = 8           # ... before giving up


@dataclass
class RunResult:
    status: str                    # finished | max_steps | aborted | error | cancelled
    summary: str
    steps: int = 0
    tool_calls: int = 0
    failures: int = 0
    shown: bool = False            # summary text was already displayed to the user as a reply
    chat: bool = False             # handled as small talk / a plain question
    tasks_done: int = 0
    tasks_total: int = 0


EventFn = Callable[[str, dict], None]


def _short(text: str, n: int = 700) -> str:
    return text if len(text) <= n else text[:n] + "\n...[cut]..."


class Agent:
    def __init__(self, *, db: Database, provider, model: str, registry: ToolRegistry, ctx: ToolContext,
                 session_id: int, project_id: int | None, config: AgentConfig | None = None,
                 on_event: EventFn | None = None):
        self.db = db
        self.provider = provider
        self.model = model
        self.registry = registry
        self.ctx = ctx
        self.session_id = session_id
        self.project_id = project_id
        self.config = config or AgentConfig()
        self.emit: EventFn = on_event or (lambda k, p: None)
        self.memory = SessionMemory(db, session_id)
        self.executor = Executor(registry, ctx)
        self.task_ids: list[int] = []
        self.step = 0
        self.cancel = threading.Event()          # set from another thread to stop the run at the next safe point
        ctx.cancelled = self.cancel.is_set

    def _check_cancel(self) -> None:
        if self.cancel.is_set():
            raise KeyboardInterrupt

    # ------------------------------------------------------------ prompt
    def _system(self) -> str:
        tasks = self.db.list_tasks(self.session_id)
        plan = "\n".join(f"{i}. [{t['status']}] {t['title']}" for i, t in enumerate(tasks, 1)) \
            or "(no plan: respond directly)"
        env = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
        prompt = SYSTEM_PROMPT.format(root=self.ctx.root, env=env, tools=self.registry.describe(), plan=plan)
        effort = EFFORT_PROMPTS.get(self.config.effort, "")
        return f"{prompt}\n\n{effort}" if effort else prompt

    def _project_context(self) -> str:
        try:
            info = inspect_project(self.ctx.root, max_tree=40)
        except OSError:
            return ""
        langs = ", ".join(info["languages"]) or "none"
        return f"Languages: {langs}\nKey files: {', '.join(info['key_files']) or 'none'}\n" + "\n".join(info["tree"][:40])

    # ------------------------------------------------------------ llm
    def _call_llm(self) -> tuple[str, str]:
        """One model call. Returns (visible_content, reasoning)."""
        messages = [{"role": "system", "content": self._system()}] + self.memory.context()
        reasoning_parts: list[str] = []

        def on_token(t: str):
            self._check_cancel()
            self.emit("token", {"text": t})

        def on_reasoning(t: str):
            self._check_cancel()
            reasoning_parts.append(t)
            self.emit("reasoning", {"text": t})

        def on_retry(attempt: int, total: int, delay: float, err: Exception):
            # The provider is about to restart the request: drop what the failed attempt streamed.
            reasoning_parts.clear()
            self.emit("retry", {"attempt": attempt, "max": total, "delay": delay, "error": str(err)})

        text = self.provider.chat(messages, self.model, stream=self.config.stream, on_token=on_token,
                                  on_reasoning=on_reasoning, max_tokens=self.config.max_tokens or None,
                                  on_retry=on_retry)
        inline, content = split_think(text)
        reasoning = "\n".join(p for p in ("".join(reasoning_parts).strip(), inline) if p)
        self.emit("assistant_done", {"text": content, "reasoning": reasoning})
        return content, reasoning

    # ------------------------------------------------------------ plan
    def make_plan(self, request: str) -> list[str]:
        if not self.config.planning:
            tasks = [request.strip()[:200]]
        else:
            self.emit("status", {"text": "Planning…"})
            try:
                tasks = Planner(self.provider, self.model).plan(request, self._project_context())
            except AuthError:
                raise
            except ProviderError as e:
                self.emit("warning", {"text": f"Planning failed ({e}); continuing with a single task."})
                tasks = [request.strip()[:200]]
        self.task_ids = self.db.replace_tasks(self.session_id, self.project_id, tasks)
        self.emit("plan", {"tasks": tasks})
        return tasks

    def _set_task(self, index: int, status: str) -> bool:
        if 1 <= index <= len(self.task_ids):
            self.db.update_task(self.task_ids[index - 1], status)
            self.emit("task", {"index": index, "status": status})
            return True
        return False

    def _counts(self) -> tuple[int, int]:
        tasks = self.db.list_tasks(self.session_id)
        return sum(1 for t in tasks if t["status"] == "done"), len(tasks)

    def _result(self, status: str, summary: str, **kw) -> RunResult:
        done, total = self._counts()
        return RunResult(status, summary, tasks_done=done, tasks_total=total, **kw)

    # ------------------------------------------------------------ main loop
    def run(self, request: str) -> RunResult:
        try:
            return self._run(request)
        except KeyboardInterrupt:
            self.memory.add("user", "[The user cancelled the previous run before it finished.]")
            return self._result("cancelled", "Cancelled by user.", steps=self.step)

    def _run(self, request: str) -> RunResult:
        cfg = self.config
        self.memory.add("user", request)
        if not self.db.get_session(self.session_id)["title"]:
            self.db.set_session_title(self.session_id, request.strip().splitlines()[0])

        chat_mode = cfg.detect_chat and is_conversational(request)
        if chat_mode:
            self.task_ids = self.db.replace_tasks(self.session_id, self.project_id, [])
        else:
            try:
                self.make_plan(request)
            except ProviderError as e:
                self.emit("error", {"text": str(e)})
                return self._result("error", str(e))

        failures_in_row = total_failures = tool_count = stalls = trunc_in_row = 0
        stall_limit = max(cfg.max_nudges, cfg.max_retries)
        last_failed_sig = None
        same_fail_count = 0
        last_ok_sig = None
        repeat_streak = 0
        self.step = 0

        while True:
            self._check_cancel()
            self.step += 1
            step = self.step
            if cfg.max_steps and step > cfg.max_steps:
                break
            self.emit("step", {"n": step, "max": cfg.max_steps})
            try:
                text, _reasoning = self._call_llm()
            except RateLimitError as e:
                self.emit("error", {"text": f"Rate limit persisted after retries: {e}"})
                return self._result("error", f"Rate limited: {e}", steps=step, tool_calls=tool_count,
                                    failures=total_failures)
            except ProviderError as e:
                self.emit("error", {"text": str(e)})
                return self._result("error", str(e), steps=step, tool_calls=tool_count, failures=total_failures)

            if not text.strip():
                failures_in_row += 1
                total_failures += 1
                self.emit("warning", {"text": "The model returned an empty reply; asking it to continue."})
                if failures_in_row > cfg.max_retries:
                    return self._result("aborted", "The model kept returning empty replies.", steps=step,
                                        tool_calls=tool_count, failures=total_failures)
                self.memory.add("user", "Your last reply was empty. Continue the task, or call finish.")
                continue

            # ---- reply cut off by the output-token limit (unfinished ```tool block)
            if is_truncated(text):
                trunc_in_row += 1
                failures_in_row += 1
                total_failures += 1
                self.memory.add("assistant", _short(text, 1500))
                self.emit("warning", {"text": "The reply hit the output limit and was cut off — asking for smaller pieces."})
                if trunc_in_row > cfg.max_retries:
                    msg = ("Replies keep getting cut off by the output limit. Raise Settings → Max reply tokens, "
                           "or use a model with a larger output limit.")
                    self.emit("error", {"text": msg})
                    return self._result("aborted", msg, steps=step, tool_calls=tool_count, failures=total_failures)
                self.memory.add("user", (
                    "Your reply was CUT OFF by the output limit in the middle of a tool call, so NOTHING was run. "
                    "Redo it in smaller pieces: put at most ~100 lines of content in each tool call. For a large file, "
                    "write_file the first part, then append_file the rest in separate calls (one per reply is fine). "
                    "Do not repeat explanations; go straight to the tool call."))
                continue
            trunc_in_row = 0

            self.memory.add("assistant", text)
            calls, parse_errors = parse_tool_calls(text)

            if parse_errors and not calls:
                failures_in_row += 1
                total_failures += 1
                msg = ("Tool call could not be parsed:\n" + "\n".join(parse_errors) +
                       "\nUse a ```tool block containing valid JSON (one object per block).")
                self.emit("warning", {"text": "A tool call was malformed; asking the model to fix it."})
                self.memory.add("user", msg)
                if failures_in_row > cfg.max_retries:
                    return self._result("aborted", "Too many malformed tool calls.", steps=step,
                                        tool_calls=tool_count, failures=total_failures)
                continue

            if not calls:
                done, total = self._counts()
                pending = total > done
                asking = text.rstrip().endswith("?")
                announces = announces_action(text)
                # A closing summary is only believable if something actually ran and it promises nothing more.
                wraps_up = tool_count > 0 and not announces and bool(_CLAIMS_DONE.search(text))
                if not chat_mode and pending and not asking and not wraps_up:
                    if stalls < stall_limit:
                        stalls += 1
                        self.emit("warning", {"text": f"No tool call in that reply; pushing the model on "
                                                      f"({stalls}/{stall_limit})."})
                        self.memory.add("user", STALL_NUDGE if stalls == 1 else STALL_NUDGE_HARD)
                        continue
                    if announces or tool_count == 0:
                        # Never report unfinished work as done: leave the tasks open so "continue" can resume.
                        msg = (f"Stopped: the model kept {'announcing what it would do' if announces else 'replying'} "
                               f"without calling any tool ({done}/{total} tasks done, {tool_count} tool calls). "
                               "Send \"continue\" to try again, or switch to a model that follows tool instructions better.")
                        self.emit("error", {"text": msg})
                        return self._result("aborted", msg, steps=step, tool_calls=tool_count,
                                            failures=total_failures)
                    # Real work was done and the closing reply promises nothing more: accept it as the answer.
                self._finish_tasks()
                return self._result("finished", strip_tool_blocks(text) or text.strip(), steps=step,
                                    tool_calls=tool_count, failures=total_failures, shown=True, chat=chat_mode and tool_count == 0)

            stalls = 0          # the model is acting again: the next stall gets a fresh set of nudges
            results_text: list[str] = []
            if parse_errors:
                results_text.append("Some tool blocks were invalid and were skipped: " + "; ".join(parse_errors))
            finished: str | None = None
            any_fail = False
            for call in calls:
                if call.name == "finish":
                    finished = str(call.args.get("summary", "")).strip() or "Task complete."
                    break
                if call.name == "task_done":
                    try:
                        ok = self._set_task(int(call.args.get("index", 0)), "done")
                    except (TypeError, ValueError):
                        ok = False
                    results_text.append("task_done: OK" if ok else "task_done: invalid index")
                    continue
                self._check_cancel()
                self.emit("tool_call", {"name": call.name, "args": call.args})
                result = self.executor.run(call)
                tool_count += 1
                self.db.log_run(self.session_id, step, "tool", call.name, call.args, result.output, result.ok)
                self.emit("tool_result", {"name": call.name, "ok": result.ok, "output": result.output})
                results_text.append(f"Tool `{call.name}` result:\n{result.render()}")
                sig = (call.name, json.dumps(call.args, sort_keys=True, default=str)[:300])
                if not result.ok:
                    any_fail = True
                    same_fail_count = same_fail_count + 1 if sig == last_failed_sig else 1
                    last_failed_sig = sig
                    last_ok_sig, repeat_streak = None, 0
                else:
                    full_sig = sig + (hashlib.md5(result.output.encode("utf-8", "replace")).hexdigest(),)
                    repeat_streak = repeat_streak + 1 if full_sig == last_ok_sig else 1
                    last_ok_sig = full_sig

            if finished is not None:
                self._finish_tasks()
                self.db.log_run(self.session_id, step, "finish", "finish", "", finished, True)
                return self._result("finished", finished, steps=step, tool_calls=tool_count,
                                    failures=total_failures, shown=False, chat=chat_mode and tool_count == 0)

            if any_fail:
                failures_in_row += 1
                total_failures += 1
            else:
                failures_in_row = 0
                same_fail_count = 0
                last_failed_sig = None

            feedback = "\n\n".join(results_text)
            if any_fail:
                feedback += ("\n\nA tool failed. Diagnose the error from the output above, fix the cause "
                             f"and try again ({max(cfg.max_retries - failures_in_row + 1, 0)} attempt(s) left before stopping).")
            if repeat_streak >= cfg.loop_warn:
                feedback += ("\n\nYou have made the same call with the same result several times. "
                             "Change your approach, or call finish if the task is done or you are blocked.")
            self.memory.add("user", feedback)

            if repeat_streak >= cfg.loop_abort:
                msg = "Stopped: the agent kept repeating the same action with the same result (stuck in a loop)."
                self.emit("error", {"text": msg})
                return self._result("aborted", msg, steps=step, tool_calls=tool_count, failures=total_failures)
            if same_fail_count > cfg.max_retries or failures_in_row > cfg.max_retries:
                msg = (f"Stopped after {max(failures_in_row, same_fail_count)} failing attempts in a row. "
                       "The last error is in the history; adjust the request or fix it manually.")
                self.emit("error", {"text": msg})
                return self._result("aborted", msg, steps=step, tool_calls=tool_count, failures=total_failures)

        msg = f"Reached the step limit ({cfg.max_steps}). Send another message to continue, or raise the limit in Settings."
        self.emit("warning", {"text": msg})
        return self._result("max_steps", msg, steps=cfg.max_steps, tool_calls=tool_count, failures=total_failures)

    def _finish_tasks(self) -> None:
        for i, t in enumerate(self.db.list_tasks(self.session_id), 1):
            if t["status"] != "done":
                self._set_task(i, "done")
