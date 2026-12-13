"""Agent-loop, context, completion-evidence, native tool-calling and safety regressions (no network)."""
import json
import sqlite3

import pytest

from core.context import ContextManager, covers, history_budget
from core.memory import SessionMemory, flatten
from core.orchestrator import Agent, AgentConfig
from core.progress import classify
from database.db import Database
from providers.base import ContextLengthError, Reply, ToolsUnsupportedError, make_call
from providers.gemini import SKIP_SIGNATURE, GeminiProvider
from providers.nvidia import NvidiaProvider
from tests.conftest import FakeResp, FakeSession, ScriptedProvider, tool_block
from tools.base import ToolContext, default_registry
from tools.security import REDACTED

FILES = ["relay.js", "audio.js", "session.js", "index.html"]


@pytest.fixture
def env(db, tmp_path):
    proj = tmp_path / "work"
    proj.mkdir()
    for n in FILES:
        (proj / n).write_text("".join(f"// {n} line {i} {'x' * 60}\n" for i in range(160)))
    pid = db.create_project("work", str(proj))
    sid = db.create_session(pid, "nvidia", "fake-model")
    ctx = ToolContext(root=proj, approve=lambda *a: True, backup_dir=tmp_path / "bk", auto_approve="edits",
                      command_timeout=30)
    events = []

    def make(replies, provider=None, **cfg):
        prov = provider or ScriptedProvider(replies)
        cfg.setdefault("planning", False)
        agent = Agent(db=db, provider=prov, model="fake-model", registry=default_registry(), ctx=ctx,
                      session_id=sid, project_id=pid, config=AgentConfig(**cfg),
                      on_event=lambda k, p: events.append((k, p)))
        return agent, prov

    return type("E", (), dict(make=staticmethod(make), db=db, sid=sid, proj=proj, ctx=ctx, events=events))


def reads(*names):
    return "\n".join(tool_block("read_file", path=n) for n in names)


def results(env, name):
    return [p for k, p in env.events if k == "tool_result" and p["name"] == name]


# ------------------------------------------------------------ the reported loop
def test_alternating_reads_without_implementing_are_stopped(env):
    """The model re-reads four files, keeps promising app.js and never writes it."""
    cycle = ["I will implement app.js.\n" + tool_block("read_file", path=n) for n in FILES]
    agent, prov = env.make(cycle * 10)
    r = agent.run("implement app.js")
    assert r.status == "aborted" and not (env.proj / "app.js").exists() and r.tasks_done == 0
    assert len(prov.requests) <= 16                              # used to run for as long as the model liked
    assert any("UNCHANGED" in p["output"] for p in results(env, "read_file"))


def test_agent_is_steered_from_repeated_reads_to_the_implementation(env):
    replies = [reads(*FILES), reads(*FILES),
               tool_block("write_file", path="app.js", content="console.log(1)\n"),
               tool_block("run_command", command="node --version || true; cat app.js && python3 -c pass"),
               tool_block("finish", summary="app.js written")]
    agent, prov = env.make(replies)
    r = agent.run("implement app.js")
    assert r.status == "finished" and (env.proj / "app.js").exists() and r.outcome == "verified"
    third = prov.requests[2]
    assert any("repeating" in m["content"] or "UNCHANGED" in m["content"] for m in third)


def test_task_done_only_replies_cannot_loop_forever(env):
    agent, _ = env.make([tool_block("task_done", index=1)] * 100)
    r = agent.run("implement it")
    assert r.status == "aborted" and r.steps <= 9 and r.tasks_done == 0


def test_identical_failing_command_is_not_executed_over_and_over(env):
    agent, _ = env.make([tool_block("read_file", path="nope")] * 10, max_retries=20)
    r = agent.run("read the file nope")
    assert r.status == "aborted" and r.tool_calls <= 3


def test_rerunning_after_a_fix_is_allowed(env):
    run = tool_block("run_command", command="python3 a.py")
    replies = []
    for i in range(5):
        replies += [tool_block("write_file", path="a.py", content=f"raise SystemExit({1 if i < 4 else 0})  # try {i}\n"), run]
    agent, _ = env.make(replies + [tool_block("finish", summary="fixed")], max_retries=10)
    r = agent.run("fix a.py")
    assert r.status == "finished" and r.outcome == "verified" and r.tool_calls == 10


# ------------------------------------------------------------ completion evidence
def test_premature_finish_is_rejected_then_labelled_untested(env):
    agent, prov = env.make([tool_block("write_file", path="a.py", content="x = 1\n"),
                            tool_block("finish", summary="done, all tests pass"),
                            tool_block("finish", summary="done")])
    r = agent.run("create a.py")
    assert r.outcome == "untested" and "NOT tested" in r.summary and r.tasks_done == 0
    assert "finish rejected" in prov.requests[-1][-1]["content"]


def test_finish_is_not_accepted_over_an_unseen_failure(env):
    agent, _ = env.make([tool_block("write_file", path="a.py", content="x=(\n") + "\n" +
                         tool_block("run_command", command="python3 a.py") + "\n" + tool_block("finish", summary="ok"),
                         tool_block("write_file", path="a.py", content="x=1\n"),
                         tool_block("run_command", command="python3 a.py"), tool_block("finish", summary="ok")])
    r = agent.run("create a.py")
    assert r.outcome == "verified" and r.steps == 4


def test_task_with_missing_files_is_not_marked_done(env):
    plan = json.dumps([{"task": "make a", "files": ["a.txt"]}, {"task": "make b", "files": ["b.txt"],
                                                              "acceptance": "b exists", "depends_on": [1]}])
    agent, prov = env.make([plan, tool_block("write_file", path="a.txt", content="a"),
                            tool_block("task_done", index=2), tool_block("finish", summary="done")], planning=True)
    r = agent.run("create a and b")
    assert (r.tasks_done, r.tasks_total) == (1, 2)
    assert [t["status"] for t in env.db.list_tasks(env.sid)] == ["done", "pending"]
    assert "done when: b exists" in prov.requests[1][0]["content"]
    assert "missing" in env.db.list_tasks(env.sid)[1]["note"]


def test_continue_resumes_the_plan_without_replanning(env):
    agent, _ = env.make([json.dumps(["one", "two"]), tool_block("list_dir")], planning=True, max_steps=1)
    assert agent.run("create things").status == "max_steps"
    agent, prov = env.make([tool_block("finish", status="blocked", summary="need a key")], planning=True)
    r = agent.run("continue")
    assert len(prov.requests) == 1 and r.outcome == "blocked" and r.tasks_total == 2
    assert {t["status"] for t in env.db.list_tasks(env.sid)} == {"blocked"}


def test_update_plan_keeps_finished_tasks(env):
    agent, _ = env.make([json.dumps(["one", "two"]), tool_block("write_file", path="a.txt", content="a"),
                         tool_block("task_done", index=1),
                         tool_block("update_plan", tasks=[{"task": "three"}]),
                         tool_block("finish", status="partial", summary="p")], planning=True)
    agent.run("create things")
    assert [(t["title"], t["status"]) for t in env.db.list_tasks(env.sid)] == [("one", "done"), ("three", "pending")]


def test_command_classification():
    cmd = lambda c, m=None: classify("run_command", {"command": c}, m)
    assert cmd("cat a.py | grep x") == "inspect" and cmd("echo ok") == "inspect"
    assert cmd("pytest -q") == "verify" and cmd("cd src && python3 app.py") == "verify"
    assert cmd("pip install flask") == "execute" and cmd("cat > a.py <<EOF\nx\nEOF") == "execute"


# ------------------------------------------------------------ read ledger & context
def test_unchanged_reads_are_not_resent_but_external_edits_are_seen(env):
    def edit_outside(reply):
        def provider_reply():
            (env.proj / "relay.js").write_text("changed outside\n")
            return reply
        return provider_reply

    class Outside(ScriptedProvider):
        def chat(self, *a, **kw):
            if self.replies and callable(self.replies[0]):
                self.replies[0] = self.replies[0]()
            return super().chat(*a, **kw)

    prov = Outside([reads("relay.js"), reads("relay.js"), edit_outside(reads("relay.js")), "It changed."])
    agent, _ = env.make([], provider=prov)
    agent.run("explain relay.js")
    out = [p["output"] for p in results(env, "read_file")]
    assert "line 1" in out[0] and "UNCHANGED" in out[1] and "changed outside" in out[2]


def test_large_files_are_paged_not_silently_cut(env):
    (env.proj / "big.py").write_text("".join(f"v{i} = {i}\n" for i in range(3000)))
    reg = default_registry()
    first = reg.execute(env.ctx, "read_file", {"path": "big.py"})
    assert "continue with start_line=" in first.output and "truncated" not in first.output
    nxt = first.meta["end"] + 1
    assert f"v{nxt - 1} = " in reg.execute(env.ctx, "read_file", {"path": "big.py", "start_line": str(nxt)}).output


def test_context_keeps_calls_with_results_and_the_current_request(db):
    sid = db.create_session(None, "n", "m")
    mem = SessionMemory(db, sid)
    mem.add("user", "OLD REQUEST")
    mem.add("assistant", "x" * 9000)
    mem.add("user", "CURRENT REQUEST")
    for i in range(20):
        mem.add("assistant", "", tool_calls=[{"id": f"c{i}", "name": "read_file", "args": {"path": f"f{i}"}}])
        mem.add("tool", "L" * 3000, tool_call_id=f"c{i}", name="read_file",
                meta={"tool_result": True, "reads": [{"path": f"f{i}", "sha": "s", "start": 1, "end": 9}]})
    ctx = mem.context(budget_tokens=5000, facts="Files changed: a.py")
    text = json.dumps(ctx)
    assert "CURRENT REQUEST" in text and "Files changed: a.py" in text
    ids = [c["id"] for m in ctx for c in m.get("tool_calls") or []]
    assert ids == [m["tool_call_id"] for m in ctx if m["role"] == "tool"] and ids[-1] == "c19"
    assert covers(ctx, {"path": "f19", "sha": "s", "start": 1, "end": 9})
    assert not covers(ctx, {"path": "f0", "sha": "s", "start": 1, "end": 9})       # dropped -> may be read again


def test_model_budgets_differ():
    assert history_budget("qwen/qwen2.5-coder-32b-instruct", 3000, 8192) < history_budget("gemini-3.8-flash", 3000, 8192)
    assert history_budget("unknown", 1000, 8192, setting=6000) == 6000


def test_context_length_error_trims_and_retries(env):
    agent, prov = env.make([ContextLengthError("too long"), "Hello!"])
    assert agent.run("hi").status == "finished" and len(prov.requests) == 2


def test_interrupted_tool_call_is_repaired(db):
    sid = db.create_session(None, "n", "m")
    mem = SessionMemory(db, sid)
    mem.add("user", "go")
    mem.add("assistant", "", tool_calls=[{"id": "a", "name": "run_command", "args": {}}])
    mem.add("user", "continue")
    ctx = mem.context()
    assert [m["role"] for m in ctx] == ["user", "assistant", "tool", "user"]
    assert "may or may not have" in ctx[2]["content"]


# ------------------------------------------------------------ native tool calling
class Native(ScriptedProvider):
    def supports_tools(self, model):
        return True

    def chat(self, messages, model, tools=None, **kw):
        self.tools = tools
        self.requests.append(messages)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def call(name, i="1", **args):
    return make_call(i, name, args)


def test_native_multiple_calls_and_results(env):
    prov = Native([Reply("", [call("write_file", "a", path="a.txt", content="A"),
                              call("read_file", "b", path="a.txt")]),
                   Reply("", [call("finish", "c", summary="ok")])])
    agent, _ = env.make([], provider=prov)
    assert agent.run("create a.txt").outcome == "done"
    sent = prov.requests[1]
    assert [m.get("tool_call_id") for m in sent if m["role"] == "tool"] == ["a", "b"]
    assert "Calling tools\nUse the function-calling" in sent[0]["content"]
    assert {t["name"] for t in prov.tools} >= {"write_file", "finish", "update_plan"}


def test_native_rejection_falls_back_to_text_and_is_remembered(env):
    prov = Native([ToolsUnsupportedError("no tools"), Reply("Hello")])
    agent, _ = env.make([], provider=prov)
    assert agent.run("hi").status == "finished" and prov.tools is None
    assert not env.make([], provider=Native([]))[0].native


def test_malformed_native_arguments_recover_in_text_mode(env):
    bad = Reply("", [make_call("x", "write_file", "{not json")])
    prov = Native([bad, bad, Reply(tool_block("finish", status="blocked", summary="b"))])
    agent, _ = env.make([], provider=prov)
    r = agent.run("create a")
    assert r.outcome == "blocked" and prov.tools is None and r.tool_calls == 0


def test_nvidia_streamed_tool_call_fragments():
    def sse(delta, finish=None):
        return "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]})

    lines = [sse({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "read_file", "arguments": '{"pa'}}]}),
             sse({"tool_calls": [{"index": 0, "function": {"arguments": 'th": "a"}'}},
                                 {"index": 1, "id": "c2", "function": {"name": "list_dir", "arguments": "{}"}}]}),
             sse({}, "tool_calls"), "data: [DONE]"]
    session = FakeSession([FakeResp(429, {"error": {"message": "slow"}}), FakeResp(lines=lines)])
    prov = NvidiaProvider("k", session=session, sleep=lambda s: None)
    spec = default_registry().get("read_file").spec()
    history = [{"role": "assistant", "content": "", "tool_calls": [{"id": "z", "name": "list_dir", "args": {}}]},
               {"role": "tool", "tool_call_id": "z", "name": "list_dir", "content": "ok"}]
    reply = prov.chat(history, "meta/llama-3.3-70b-instruct", tools=[spec])
    assert [(c["id"], c["name"], c["args"]) for c in reply.tool_calls] == [
        ("c1", "read_file", {"path": "a"}), ("c2", "list_dir", {})]
    body = session.calls[-1]["json"]
    assert body["tools"][0]["function"]["parameters"]["required"] == ["path"]
    assert body["messages"][0]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_gemini_function_calls_keep_signatures_and_ids():
    parts = [{"functionCall": {"name": "read_file", "args": {"path": "a"}, "id": "g1"}, "thoughtSignature": "SIG"}]
    body = {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}]}
    for stream, resp in ((False, FakeResp(body=body)), (True, FakeResp(lines=["data: " + json.dumps(body)]))):
        session = FakeSession([resp])
        reply = GeminiProvider("k", session=session).chat([{"role": "user", "content": "x"}], "gemini-3.8-flash",
                                                          stream=stream, tools=default_registry().specs())
        assert reply.tool_calls[0]["signature"] == "SIG" and reply.tool_calls[0]["id"] == "g1"
    decls = session.calls[0]["json"]["tools"][0]["functionDeclarations"]
    assert "parameters" not in next(d for d in decls if d["name"] == "project_info")
    _, contents = GeminiProvider.convert_messages([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "g1", "name": "a", "args": {}, "signature": "SIG"},
                                                            {"id": "g2", "name": "b", "args": {}}]},
        {"role": "tool", "tool_call_id": "g1", "name": "a", "content": "1"},
        {"role": "tool", "tool_call_id": "g2", "name": "b", "content": "2"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "n1", "name": "c", "args": {}}]}])
    assert contents[1]["parts"][0]["thoughtSignature"] == "SIG" and "thoughtSignature" not in contents[1]["parts"][1]
    assert [p["functionResponse"]["id"] for p in contents[2]["parts"]] == ["g1", "g2"]
    assert contents[3]["parts"][0]["thoughtSignature"] == SKIP_SIGNATURE


def test_text_block_containing_code_fences_parses():
    from core.executor import parse_tool_calls
    text = '```tool\n{"tool": "write_file", "args": {"path": "R.md", "content": "# t\n```sh\nls\n```\n"}}\n```'
    calls, errors = parse_tool_calls(text)
    assert not errors and calls[0].args["content"].count("```") == 2


# ------------------------------------------------------------ safety, storage
def test_secrets_never_reach_the_model(env):
    reg = default_registry()
    key = "nvapi-" + "s3cr3t" * 5
    (env.proj / ".env").write_text(f"NVIDIA_API_KEY={key}\nPORT=1\n")
    (env.proj / "cfg.py").write_text(f"KEY = '{key}'\n")
    for name, args in (("read_file", {"path": ".env"}), ("read_file", {"path": "cfg.py"}),
                       ("run_command", {"command": "cat .env"}), ("search_files", {"pattern": "nvapi"})):
        env.ctx.auto_approve = "all"
        assert key not in reg.execute(env.ctx, name, args).output
    assert not reg.execute(env.ctx, "write_file", {"path": ".env", "content": f"NVIDIA_API_KEY={REDACTED}"}).ok
    assert key in (env.proj / ".env").read_text()
    env.ctx.approve = lambda *a: False
    (env.proj / "server.pem").write_text("x")
    assert not reg.execute(env.ctx, "read_file", {"path": "server.pem"}).ok


def test_editing_never_truncates_or_corrupts(env):
    reg = default_registry()
    (env.proj / "big.txt").write_text("head\n" + "a" * 400_000 + "\ntail\n")
    assert reg.execute(env.ctx, "edit_file", {"path": "big.txt", "old": "head", "new": "HEAD"}).ok
    assert (env.proj / "big.txt").read_text().endswith("tail\n")
    (env.proj / "latin.txt").write_bytes(b"caf\xe9 x\n")
    assert not reg.execute(env.ctx, "edit_file", {"path": "latin.txt", "old": "x", "new": "y"}).ok
    (env.proj / "crlf.txt").write_bytes(b"a\r\nb\r\n")
    assert reg.execute(env.ctx, "edit_file", {"path": "crlf.txt", "old": "a\nb", "new": "a\nc"}).ok
    assert (env.proj / "crlf.txt").read_bytes() == b"a\r\nc\r\n"


def test_run_tests_cannot_bypass_the_destructive_prompt(env):
    asked = []
    env.ctx.auto_approve = "all"
    env.ctx.approve = lambda kind, *a: asked.append(kind) and False
    assert not default_registry().execute(env.ctx, "run_tests", {"command": "rm -rf ."}).ok
    assert asked == ["destructive"] and (env.proj / "relay.js").exists()


def test_old_database_is_migrated_in_place(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript("""CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL,
        role TEXT NOT NULL, content TEXT NOT NULL, created_at REAL NOT NULL);
        INSERT INTO messages(session_id, role, content, created_at) VALUES (1, 'user', 'kept', 0);""")
    old.commit()
    old.close()
    db = Database(path)
    assert db.get_messages(1)[0]["content"] == "kept" and db.get_messages(1)[0]["extra"] is None
    db.close()
    Database(path).close()                       # running the migration twice is harmless


def test_task_done_respects_dependencies(env):
    plan = json.dumps([{"task": "a"}, {"task": "b", "depends_on": [1]}])
    agent, prov = env.make([plan, tool_block("list_dir"), tool_block("task_done", index=2),
                            tool_block("finish", status="partial", summary="p")], planning=True)
    agent.run("create things")
    assert "depends on unfinished" in prov.requests[-1][-1]["content"]


def test_source_that_contains_the_placeholder_stays_editable(env):
    (env.proj / "s.py").write_text(f"MARK = '{REDACTED}'\nX = 1\n")
    reg = default_registry()
    assert reg.execute(env.ctx, "edit_file", {"path": "s.py", "old": f"'{REDACTED}'", "new": f"'{REDACTED}' "}).ok
    assert not reg.execute(env.ctx, "write_file", {"path": "new.py", "content": REDACTED}).ok


@pytest.mark.parametrize("writes, verdict", [(True, "PASS"), (False, "FAIL")])
def test_live_check_script_reports_without_keys(monkeypatch, capsys, writes, verdict):
    from scripts import live_check
    key = "nvapi-" + "k" * 30
    body = "import './relay.js'; import './audio.js'; import './session.js'; // start\n"
    replies = ['["make app"]'] + ([tool_block("write_file", path="app.js", content=body),
                                   tool_block("finish", summary=key)] if writes
                                  else [tool_block("finish", status="blocked", summary=key)])

    class Fake(ScriptedProvider):
        key_env = "NVIDIA_API_KEY"

        def __init__(self, k):
            super().__init__(replies)

    monkeypatch.setitem(live_check.PROVIDER_CLASSES, "nvidia", Fake)
    monkeypatch.setenv("NVIDIA_API_KEY", key)
    assert live_check.check("nvidia", "fake") is writes
    out = capsys.readouterr().out
    assert f"verdict: {verdict}" in out and key not in out


def test_history_search_is_offered_only_after_trimming_and_finds_old_facts(env):
    mem = SessionMemory(env.db, env.sid)
    mem.add("user", "the deploy password hint is in notes: banana-42")
    for _ in range(30):
        mem.add("assistant", "filler " * 500)
        mem.add("user", "more")
    agent, prov = env.make([tool_block("search_history", query="banana"), "Found it."], context_tokens=4000)
    agent.run("what was that hint?")
    assert "- search_history" in prov.requests[0][0]["content"]
    assert "banana-42" in prov.requests[1][-1]["content"]
    fresh = env.db.create_session(env.db.get_session(env.sid)["project_id"], "n", "m")
    agent, prov = env.make(["Hi"])
    agent.memory.session_id = agent.session_id = fresh
    agent.run("hi")
    assert "- search_history" not in prov.requests[0][0]["content"] and "- git_log" not in prov.requests[0][0]["content"]


def test_too_many_reply_tokens_is_lowered_and_retried(env):
    from providers.base import ProviderError
    agent, prov = env.make([ProviderError("API error (400): max_tokens must be <= 4096"), "Hello!"])
    assert agent.run("hi").status == "finished" and agent._reply_cap == 4096


def test_tool_log_and_backups_are_capped(env, monkeypatch):
    monkeypatch.setattr(Database, "MAX_RUNS", 3)
    for i in range(6):
        env.db.log_run(env.sid, i, "tool", "x", "", "", True)
    assert len(env.db.list_runs(env.sid)) == 3
    monkeypatch.setattr(ToolContext, "MAX_BACKUP_BYTES", 30_000)
    for n in FILES:
        newest = env.ctx.backup(env.proj / n)
    kept = list(env.ctx.backup_dir.glob("*.bak"))
    assert newest in kept and sum(p.stat().st_size for p in kept) <= 30_000


# ------------------------------------------------------------ defects found in independent review
def test_git_commit_keeps_tracked_credential_files(env):
    reg = default_registry()
    env.ctx.auto_approve = "all"
    git = lambda c: reg.execute(env.ctx, "run_command", {"command": f"git -c user.name=t -c user.email=t@t {c}"}).output
    (env.proj / "config.env").write_text("A=1\nDB_PASS=hunter2hunter2\n")
    git("init -q")
    git("add -A")
    git("commit -qm first")
    (env.proj / "config.env").write_text("A=2\nDB_PASS=hunter2hunter2\n")
    assert "hunter2" not in reg.execute(env.ctx, "git_diff", {}).output
    (env.proj / "relay.js").write_text("changed\n")
    reg.execute(env.ctx, "git_commit", {"message": "second"})
    assert "config.env" in git("ls-files") and "config.env" not in git("show --name-status --format= HEAD")


def test_editing_env_returns_no_secrets(env):
    (env.proj / ".env").write_text("DEBUG=0\nPLAIN=topsecretvalue\nMONGO_URI=mongodb://u:s3cretpw@h/db\n")
    reg = default_registry()
    out = reg.execute(env.ctx, "edit_file", {"path": ".env", "old": "DEBUG=0", "new": "DEBUG=1"}).output
    assert "topsecretvalue" not in out and "s3cretpw" not in out
    env.ctx.auto_approve = "all"
    assert "s3cretpw" not in reg.execute(env.ctx, "run_command", {"command": "cat .env"}).output


def test_ordinary_words_are_not_redacted(env):
    (env.proj / ".env").write_text("AUTH_METHOD=password\nAUTHOR=somebody\nDB_PASSWORD=changeme\n")
    (env.proj / "a.py").write_text("password = somebody\n")
    assert "password = somebody" in default_registry().execute(env.ctx, "read_file", {"path": "a.py"}).output


def test_questions_about_code_need_no_changes(env):
    agent, prov = env.make(["It prints a greeting."])
    r = agent.run("explain the code in relay.js")
    assert len(prov.requests) == 1 and r.status == "finished" and not agent.tracker.implementation


def test_delete_task_closes_without_recreating_or_testing(env):
    (env.proj / "old.py").write_text("x\n")
    plan = json.dumps([{"task": "delete old.py", "files": ["old.py"]}])
    agent, _ = env.make([plan, tool_block("delete_path", path="old.py"), tool_block("finish", summary="gone")],
                        planning=True)
    r = agent.run("delete old.py")
    assert r.outcome == "done" and r.tasks_done == 1


@pytest.mark.parametrize("cmd", ["rm -rf build", "cp a.py test.py", "chmod +x app.py", "node --version",
                                 "npm install left-pad", "mkdir test"])
def test_commands_that_test_nothing_are_not_verification(cmd):
    assert classify("run_command", {"command": cmd}, {"app.py", "a.py"}) != "verify"


@pytest.mark.parametrize("cmd", ["python3 app.py", "npm test", "npm run build", "make", "./run.sh", "gcc a.c"])
def test_real_runs_are_verification(cmd):
    assert classify("run_command", {"command": cmd}) == "verify"


def test_latest_results_survive_a_trailing_note(db):
    sid = db.create_session(None, "n", "m")
    mem = SessionMemory(db, sid)
    mem.add("user", "go")
    calls = [{"id": str(i), "name": "read_file", "args": {}} for i in range(6)]
    mem.add("assistant", "", tool_calls=calls)
    for c in calls:
        mem.add("tool", "L" * 9000, tool_call_id=c["id"], name="read_file", meta={"tool_result": True})
    mem.add("user", "advice", meta={"nudge": True})
    ctx = mem.context(budget_tokens=5000)
    results = [m["content"] for m in ctx if m["role"] == "tool"]
    assert len(results) == 6 and results[0] == "L" * 9000 and ctx[-1]["content"] == "advice"


def test_only_a_real_no_tools_error_disables_native_calling():
    from providers.base import ProviderError
    check = lambda msg: NvidiaProvider("k").check_response(FakeResp(400, {"error": {"message": msg}}))
    for msg in ('"auto" tool choice requires --enable-auto-tool-choice', "This model does not support tool use",
                "Function calling is not enabled for models/x"):
        with pytest.raises(ToolsUnsupportedError):
            check(msg)
    for msg in ("Function call is missing a thought_signature in functionCall parts.",
                "messages with role 'tool' must be a response to a preceding message with 'tool_calls'"):
        with pytest.raises(ProviderError) as e:
            check(msg)
        assert not isinstance(e.value, ToolsUnsupportedError)


def test_cancel_keeps_results_of_commands_that_ran(env):
    agent, _ = env.make([tool_block("list_dir") + "\n" + tool_block("read_file", path="relay.js")])
    real = agent.executor.run

    def run(c):
        if c.name == "read_file":
            raise KeyboardInterrupt
        return real(c)

    agent.executor.run = run
    assert agent.run("look around").status == "cancelled"
    assert any("Tool `list_dir` result" in m["content"] for m in agent.memory.all())


def test_omitted_history_marker_is_never_written(env):
    from tools.security import OMITTED
    assert not default_registry().execute(env.ctx, "write_file", {"path": "n.py", "content": "a " + OMITTED}).ok
