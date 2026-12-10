"""Autonomous agent loop: plan -> act -> observe -> fix, with limits."""
from __future__ import annotations

import platform
from dataclasses import dataclass, field
from typing import Callable

from database.db import Database
from providers.base import AuthError, ProviderError, RateLimitError
from tools.base import ToolContext, ToolRegistry
from tools.project import inspect_project

from .executor import Executor, ToolCall, parse_tool_calls
from .memory import SessionMemory
from .planner import Planner

SYSTEM_PROMPT = """You are CodeDroid, an autonomous coding agent running inside Android Termux (no root).
You work inside the project directory: {root}
Environment: {env}

You act by calling tools. To call a tool, output a fenced block exactly like:

```tool
{{"tool": "write_file", "args": {{"path": "app.py", "content": "print('hi')"}}}}
```

Rules:
- One or more tool blocks per reply are allowed; they run in order. After they run you will receive the real output.
- Never invent tool output. Wait for results before claiming something worked.
- Inspect before editing (project_info, list_dir, read_file). Prefer edit_file for small changes.
- After writing code, run it or its tests. If something fails, read the error, fix the cause and retry.
- Only use toolchains that are installed (use check_toolchain). Termux packages install with `pkg install`.
- Keep going until the task is complete, then call the finish tool with a short honest summary of what was done
  and what was verified. If you are blocked, call finish and explain why.
- Use JSON strings correctly: escape quotes and newlines (\\n) inside "content".

Task management tools (no side effects on disk):
- task_done: {{"index": <1-based subtask number>}} marks a planned subtask complete.
- finish: {{"summary": "..."}} ends the run.

Available tools:
{tools}

Current plan:
{plan}
"""


@dataclass
class AgentConfig:
    max_steps: int = 25
    max_retries: int = 3          # consecutive failures tolerated before aborting
    planning: bool = True
    stream: bool = True


@dataclass
class RunResult:
    status: str                    # finished | max_steps | aborted | error | cancelled
    summary: str
    steps: int = 0
    tool_calls: int = 0
    failures: int = 0


EventFn = Callable[[str, dict], None]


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

    # ------------------------------------------------------------ prompt
    def _system(self) -> str:
        tasks = self.db.list_tasks(self.session_id)
        plan = "\n".join(f"{i}. [{t['status']}] {t['title']}" for i, t in enumerate(tasks, 1)) or "(no plan yet)"
        env = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
        return SYSTEM_PROMPT.format(root=self.ctx.root, env=env, tools=self.registry.describe(), plan=plan)

    def _project_context(self) -> str:
        try:
            info = inspect_project(self.ctx.root, max_tree=40)
        except OSError:
            return ""
        langs = ", ".join(info["languages"]) or "none"
        return f"Languages: {langs}\nKey files: {', '.join(info['key_files']) or 'none'}\n" + "\n".join(info["tree"][:40])

    # ------------------------------------------------------------ llm
    def _call_llm(self) -> str:
        messages = [{"role": "system", "content": self._system()}] + self.memory.context()
        buf: list[str] = []

        def on_token(t: str):
            buf.append(t)
            self.emit("token", {"text": t})

        text = self.provider.chat(messages, self.model, stream=self.config.stream, on_token=on_token)
        self.emit("assistant_done", {"text": text})
        return text

    # ------------------------------------------------------------ plan
    def make_plan(self, request: str) -> list[str]:
        if not self.config.planning:
            tasks = [request.strip()[:200]]
        else:
            self.emit("status", {"text": "Planning…"})
            try:
                tasks = Planner(self.provider, self.model).plan(request, self._project_context())
            except (AuthError,):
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

    # ------------------------------------------------------------ main loop
    def run(self, request: str) -> RunResult:
        cfg = self.config
        self.memory.add("user", request)
        if not self.db.get_session(self.session_id)["title"]:
            self.db.set_session_title(self.session_id, request.strip().splitlines()[0])
        try:
            self.make_plan(request)
        except ProviderError as e:
            self.emit("error", {"text": str(e)})
            return RunResult("error", str(e))
        except KeyboardInterrupt:
            return RunResult("cancelled", "Cancelled by user.")

        failures_in_row = 0
        total_failures = 0
        tool_count = 0
        last_failed_sig = None
        same_fail_count = 0

        for self.step in range(1, cfg.max_steps + 1):
            self.emit("step", {"n": self.step, "max": cfg.max_steps})
            try:
                text = self._call_llm()
            except KeyboardInterrupt:
                return RunResult("cancelled", "Cancelled by user.", self.step - 1, tool_count, total_failures)
            except RateLimitError as e:
                self.emit("error", {"text": f"Rate limit persisted after retries: {e}"})
                return RunResult("error", f"Rate limited: {e}", self.step, tool_count, total_failures)
            except ProviderError as e:
                self.emit("error", {"text": str(e)})
                return RunResult("error", str(e), self.step, tool_count, total_failures)

            if not text.strip():
                failures_in_row += 1
                total_failures += 1
                self.emit("warning", {"text": "Model returned an empty response."})
                if failures_in_row > cfg.max_retries:
                    return RunResult("aborted", "Model kept returning empty responses.", self.step, tool_count, total_failures)
                self.memory.add("user", "Your last reply was empty. Continue the task or call finish.")
                continue

            self.memory.add("assistant", text)
            calls, parse_errors = parse_tool_calls(text)

            if parse_errors and not calls:
                failures_in_row += 1
                total_failures += 1
                msg = "Tool call could not be parsed:\n" + "\n".join(parse_errors) + \
                      "\nUse a ```tool block containing valid JSON."
                self.emit("warning", {"text": msg})
                self.memory.add("user", msg)
                if failures_in_row > cfg.max_retries:
                    return RunResult("aborted", "Too many malformed tool calls.", self.step, tool_count, total_failures)
                continue

            if not calls:
                # No tool call and no finish: treat the prose as the final answer.
                self._finish_tasks()
                return RunResult("finished", text.strip(), self.step, tool_count, total_failures)

            results_text: list[str] = []
            if parse_errors:
                results_text.append("Some tool blocks were invalid: " + "; ".join(parse_errors))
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
                self.emit("tool_call", {"name": call.name, "args": call.args})
                result = self.executor.run(call)
                tool_count += 1
                self.db.log_run(self.session_id, self.step, "tool", call.name, call.args, result.output, result.ok)
                self.emit("tool_result", {"name": call.name, "ok": result.ok, "output": result.output})
                results_text.append(f"Tool `{call.name}` result:\n{result.render()}")
                if not result.ok:
                    any_fail = True
                    sig = (call.name, str(sorted(call.args.items()))[:200])
                    same_fail_count = same_fail_count + 1 if sig == last_failed_sig else 1
                    last_failed_sig = sig

            if finished is not None:
                self._finish_tasks()
                self.db.log_run(self.session_id, self.step, "finish", "finish", "", finished, True)
                return RunResult("finished", finished, self.step, tool_count, total_failures)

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
                             f"and try again ({cfg.max_retries - failures_in_row + 1} attempt(s) left before stopping).")
            self.memory.add("user", feedback)

            if same_fail_count > cfg.max_retries or failures_in_row > cfg.max_retries:
                msg = (f"Stopped after {failures_in_row} consecutive failing steps. "
                       "Last error is in the history; adjust the request or fix manually.")
                self.emit("error", {"text": msg})
                return RunResult("aborted", msg, self.step, tool_count, total_failures)

        msg = f"Reached the step limit ({cfg.max_steps}). Ask me to continue to resume."
        self.emit("warning", {"text": msg})
        return RunResult("max_steps", msg, cfg.max_steps, tool_count, total_failures)

    def _finish_tasks(self) -> None:
        for i, t in enumerate(self.db.list_tasks(self.session_id), 1):
            if t["status"] != "done":
                self._set_task(i, "done")
