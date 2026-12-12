import json

import pytest

from core.executor import parse_tool_calls
from core.memory import SessionMemory, flatten
from core.orchestrator import Agent, AgentConfig
from core.planner import parse_plan
from providers.base import AuthError, ProviderError, RateLimitError
from tests.conftest import ScriptedProvider, tool_block
from tools.base import ToolContext, default_registry


# ----------------------------------------------------------------- parsing
def test_parse_tool_calls_variants():
    text = ('Doing it.\n```tool\n{"tool": "read_file", "args": {"path": "a"}}\n```\n'
            '```tool\n{"tool": "write_file", "args": {"path": "b", "content": "line1\nline2"}}\n```')
    calls, errs = parse_tool_calls(text)
    assert [c.name for c in calls] == ["read_file", "write_file"] and not errs
    assert calls[1].args["content"] == "line1\nline2"          # raw newline in string tolerated


def test_parse_tool_calls_errors_and_ignores_plain_code():
    calls, errs = parse_tool_calls("```tool\n{not json}\n```")
    assert not calls and errs
    calls, errs = parse_tool_calls("```python\nprint('x')\n```\n```json\n{\"tool\": \"x\"}\n```")
    assert not calls and not errs                                # only ```tool fences count
    calls, _ = parse_tool_calls('```tool\n[{"tool":"a","args":{}},{"tool":"b"}]\n```')
    assert [c.name for c in calls] == ["a", "b"]


def test_parse_plan_variants():
    assert parse_plan('["a", "b"]') == ["a", "b"]
    assert parse_plan('Here:\n```json\n[{"task": "x"}, {"title": "y"}]\n```') == ["x", "y"]
    assert parse_plan("1. first\n2) second\n- third") == ["first", "second", "third"]
    assert parse_plan("") == []


def test_memory_context_trims_and_keeps_first(db):
    sid = db.create_session(None, "n", "m")
    mem = SessionMemory(db, sid)
    mem.add("user", "FIRST REQUEST")
    for i in range(40):
        mem.add("assistant" if i % 2 == 0 else "user", f"msg {i} " + "x" * 3000)
    ctx = flatten(mem.context(budget_tokens=6000), native=False)
    assert ctx[0]["content"].startswith("FIRST REQUEST") and "trimmed" in ctx[0]["content"]
    assert sum(len(m["content"]) for m in ctx) < 30000
    assert all(a["role"] != b["role"] for a, b in zip(ctx, ctx[1:]))   # roles alternate


# ----------------------------------------------------------------- agent loop
@pytest.fixture
def env(db, tmp_path):
    proj = tmp_path / "work"
    proj.mkdir()
    pid = db.create_project("work", str(proj))
    sid = db.create_session(pid, "nvidia", "fake-model")
    asked = []

    def approve(kind, summary, detail):
        asked.append(kind)
        return True

    ctx = ToolContext(root=proj, approve=approve, backup_dir=tmp_path / "bk", command_timeout=30,
                      auto_approve="edits")
    events = []

    def make(replies, **cfg):
        prov = ScriptedProvider(replies)
        agent = Agent(db=db, provider=prov, model="fake-model", registry=default_registry(), ctx=ctx,
                      session_id=sid, project_id=pid, config=AgentConfig(**cfg),
                      on_event=lambda k, p: events.append((k, p)))
        return agent, prov

    return type("E", (), dict(make=make, db=db, sid=sid, proj=proj, events=events, asked=asked))


PLAN = '["write script", "run it"]'


def test_full_task_creates_runs_and_finishes(env):
    agent, prov = env.make([
        PLAN,
        "I'll create it.\n" + tool_block("write_file", path="hello.py", content="print('hello codedroid')\n"),
        tool_block("run_command", command="python3 hello.py") + "\n" + tool_block("task_done", index=1),
        tool_block("finish", summary="Created hello.py and verified it prints the greeting."),
    ])
    r = agent.run("make a hello script")
    assert r.status == "finished" and "verified" in r.summary
    assert (env.proj / "hello.py").exists() and r.tool_calls == 2 and r.failures == 0
    kinds = [k for k, _ in env.events]
    assert "plan" in kinds and "tool_call" in kinds and "tool_result" in kinds
    # the model really received the command's output
    last_user = prov.requests[-1][-1]["content"]
    assert "hello codedroid" in last_user and "exit code 0" in last_user
    assert [t["status"] for t in env.db.list_tasks(env.sid)] == ["done", "done"]
    assert env.db.get_session(env.sid)["title"] == "make a hello script"
    assert [r["name"] for r in reversed(env.db.list_runs(env.sid))][:2] == ["write_file", "run_command"]


def test_debug_loop_error_is_fed_back_and_fixed(env):
    bad = "print(undefined_name)\n"
    agent, prov = env.make([
        PLAN,
        tool_block("write_file", path="app.py", content=bad),
        tool_block("run_command", command="python3 app.py"),
        tool_block("write_file", path="app.py", content="print('fixed')\n"),
        tool_block("run_command", command="python3 app.py"),
        tool_block("finish", summary="Fixed NameError."),
    ])
    r = agent.run("write app")
    assert r.status == "finished" and r.failures == 1
    fed_back = [m["content"] for req in prov.requests for m in req if m["role"] == "user"]
    assert any("NameError" in c and "A tool failed" in c for c in fed_back)
    assert (env.proj / "app.py").read_text() == "print('fixed')\n"


def test_retry_limit_aborts_repeated_failures(env):
    fail = tool_block("run_command", command="python3 -c 'raise SystemExit(2)'")
    agent, _ = env.make([PLAN] + [fail] * 10, max_retries=2)
    r = agent.run("implement the failing script and run it")
    assert r.status == "aborted" and r.steps <= 4 and r.failures >= 3


def test_provider_retry_is_forwarded_as_event_and_discards_stale_reasoning(env):
    agent, prov = env.make(["Hello! How can I help?"])
    original = prov.chat

    def flaky(*a, on_reasoning=None, on_retry=None, **kw):
        on_reasoning("stale thought")                       # streamed by the attempt that then failed
        on_retry(1, 3, 2.0, ProviderError("Network error: boom"))
        on_reasoning("fresh thought")
        return original(*a, on_reasoning=on_reasoning, on_retry=on_retry, **kw)

    prov.chat = flaky
    r = agent.run("hi")
    assert r.status == "finished"
    assert [p for k, p in env.events if k == "retry"] == [
        {"attempt": 1, "max": 3, "delay": 2.0, "error": "Network error: boom"}]
    done = [p for k, p in env.events if k == "assistant_done"][-1]
    assert done["reasoning"] == "fresh thought"


def test_step_limit(env):
    agent, _ = env.make([PLAN] + [tool_block("list_dir")] * 10, max_steps=3)
    r = agent.run("implement a loop and run it")
    assert r.status == "max_steps" and r.steps == 3


def test_malformed_tool_calls_recover_then_abort(env):
    bad = "```tool\n{broken\n```"
    agent, prov = env.make([PLAN, bad, tool_block("finish", status="blocked", summary="ok")])
    assert agent.run("implement x and run it").status == "finished"
    agent2, _ = env.make([PLAN] + [bad] * 8, max_retries=2)
    assert agent2.run("implement x and run it").status == "aborted"


def test_prose_only_reply_is_final_answer(env):
    agent, _ = env.make(["Python is a language."])
    r = agent.run("what is python?")
    assert r.status == "finished" and "language" in r.summary and r.chat
    assert r.tool_calls == 0


def test_announcing_without_acting_is_not_reported_as_done(env):
    """Regression: after 2 nudges any prose reply ended the run and marked every task done (0 tool calls)."""
    agent, prov = env.make([PLAN] + ["I'll inspect the project and the installed tooling first."] * 10)
    r = agent.run("implement the web chatbot and run it")
    assert r.status == "aborted" and r.tool_calls == 0
    assert r.tasks_done == 0 and r.tasks_total == 2           # nothing was faked as complete
    assert [t["status"] for t in env.db.list_tasks(env.sid)] != ["done", "done"]
    assert "continue" in r.summary
    hard = [m["content"] for req in prov.requests for m in req
            if m["role"] == "user" and "Do NOT write plans" in m["content"]]
    assert hard and "```tool" in hard[0]                       # the escalated nudge shows a concrete example call


def test_stall_nudges_follow_the_retry_setting(env):
    said = "I'll inspect the project first."
    agent, prov = env.make([PLAN] + [said] * 20, max_retries=5)
    r = agent.run("implement the web chatbot and run it")
    assert r.status == "aborted" and r.steps == 6              # first reply + 5 nudged replies
    agent, prov = env.make([PLAN] + [said] * 20, max_retries=1, max_nudges=0)
    assert agent.run("implement the web chatbot and run it").steps == 2


def test_stall_streak_resets_after_the_model_acts_again(env):
    said = "I'll check the folder."
    agent, _ = env.make([PLAN, said, tool_block("list_dir"), said, tool_block("project_info"), said,
                         tool_block("finish", summary="listed and inspected")], max_retries=1, max_nudges=1)
    r = agent.run("implement the web chatbot and run it")
    assert r.status == "finished" and r.tool_calls == 2        # three separate stalls, none exceeded the limit


def test_closing_prose_after_real_work_is_accepted(env):
    agent, prov = env.make([PLAN, tool_block("write_file", path="a.txt", content="x"),
                            "All done: a.txt now exists."])
    r = agent.run("create a.txt and verify it")
    assert r.status == "finished" and r.tool_calls == 1 and len(prov.requests) == 3   # no nudge needed
    agent, prov = env.make([PLAN, tool_block("write_file", path="b.txt", content="x")]
                           + ["b.txt is written and contains the letter x."] * 6)
    r = agent.run("create b.txt and verify it")
    assert r.status == "finished" and r.tool_calls == 1        # never calls finish, but promises nothing more


def test_claiming_done_without_running_anything_is_not_believed(env):
    agent, _ = env.make([PLAN] + ["Everything is complete."] * 10)
    r = agent.run("implement the web chatbot and run it")
    assert r.status == "aborted" and r.tasks_done == 0


def test_let_me_know_is_not_an_announcement():
    from core.orchestrator import announces_action
    assert announces_action("I'll inspect the project first.")
    assert announces_action("I’ll inspect the project and installed Kilo tooling first.")   # curly apostrophe
    assert announces_action("I’m inspecting the project and local executables now.")
    assert announces_action("Let me check the config, then run the tests.")
    assert announces_action("Next, I will create the server file.")
    assert not announces_action("Done. Let me know if you want changes.")
    assert not announces_action("I created app.py and ran the tests; all pass.")


def test_provider_errors_reported_not_raised(env):
    agent, _ = env.make([PLAN, RateLimitError("429 again")])
    r = agent.run("implement x and run it")
    assert r.status == "error" and "Rate limited" in r.summary
    agent, _ = env.make([AuthError("bad key")])
    assert agent.run("implement x and run it").status == "error"
    # planning failure (non-auth) degrades to a single task, run continues
    agent, _ = env.make([ProviderError("plan boom")] + [tool_block("finish", summary="done anyway")] * 2)
    r = agent.run("implement x and run it")
    assert r.status == "finished" and any(k == "warning" for k, _ in env.events)
    assert r.outcome == "unchanged" and r.tasks_done == 0       # insisting does not make it "done"


def test_destructive_requests_go_through_approval(env):
    (env.proj / "old.txt").write_text("x")
    agent, _ = env.make([PLAN, tool_block("delete_path", path="old.txt"), tool_block("finish", summary="d")])
    agent.run("delete old")
    assert "destructive" in env.asked and not (env.proj / "old.txt").exists()


def test_planning_can_be_disabled_and_session_resumes(env):
    agent, prov = env.make([tool_block("finish", summary="one")], planning=False)
    agent.run("first job")
    assert len(prov.requests) == 1                               # no planner call
    agent2, prov2 = env.make(["Follow-up answer."], planning=False)
    agent2.run("second job")
    history = [m["content"] for m in prov2.requests[0] if m["role"] != "system"]
    assert any("first job" in h for h in history)               # earlier turn is in context
    system = prov2.requests[0][0]["content"]
    assert "write_file" in system and str(env.proj) in system
