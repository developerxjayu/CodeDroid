import os
import shutil
import sys

import pytest

from tests.conftest import FakeResp, FakeSession
from tools.base import ToolContext, default_registry
from tools.terminal import is_destructive
from tools.testing import detect_test_command
from tools import web as webtool

REG = default_registry()


@pytest.fixture
def proj(tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    return p


def make_ctx(proj, tmp_path, answer=True, auto="off", **kw):
    asked = []

    def approve(kind, summary, detail):
        asked.append((kind, summary, detail))
        return answer

    ctx = ToolContext(root=proj, approve=approve, backup_dir=tmp_path / "bk", auto_approve=auto,
                      command_timeout=20, **kw)
    ctx.asked = asked
    return ctx


def run(ctx, tool, **args):
    return REG.execute(ctx, tool, args)


# ----------------------------------------------------------------- filesystem
def test_write_read_new_file_needs_no_approval(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path)
    r = run(ctx, "write_file", path="src/a.py", content="print(1)\nprint(2)\n")
    assert r.ok and (proj / "src/a.py").read_text().startswith("print(1)")
    assert ctx.asked == []
    out = run(ctx, "read_file", path="src/a.py").output
    assert "    1| print(1)" in out
    assert "    2| print(2)" in run(ctx, "read_file", path="src/a.py", start_line=2).output


def test_overwrite_shows_diff_creates_backup(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path)
    (proj / "f.txt").write_text("one\ntwo\n")
    r = run(ctx, "write_file", path="f.txt", content="one\nTWO\n")
    assert r.ok and (proj / "f.txt").read_text() == "one\nTWO\n"
    kind, summary, detail = ctx.asked[0]
    assert kind == "edit" and "-two" in detail and "+TWO" in detail
    backups = list((tmp_path / "bk").glob("*f.txt.bak"))
    assert len(backups) == 1 and backups[0].read_text() == "one\ntwo\n"


def test_declined_edit_leaves_file_untouched(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path, answer=False)
    (proj / "f.txt").write_text("keep")
    r = run(ctx, "write_file", path="f.txt", content="changed")
    assert not r.ok and "declined" in r.output and (proj / "f.txt").read_text() == "keep"


def test_auto_approve_edits_skips_prompt_but_not_destructive(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path, auto="edits")
    (proj / "f.txt").write_text("a")
    assert run(ctx, "write_file", path="f.txt", content="b").ok
    assert ctx.asked == []
    assert run(ctx, "delete_path", path="f.txt").ok
    assert ctx.asked and ctx.asked[0][0] == "destructive"
    ctx_all = make_ctx(proj, tmp_path, auto="all")
    (proj / "g.txt").write_text("a")
    run(ctx_all, "delete_path", path="g.txt")
    assert ctx_all.asked and ctx_all.asked[0][0] == "destructive"   # even "all" asks for deletes


def test_edit_file_rules(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path)
    (proj / "e.py").write_text("x = 1\ny = 1\nx = 1\n")
    assert "matches 2" in run(ctx, "edit_file", path="e.py", old="x = 1", new="x = 2").output
    assert "not found" in run(ctx, "edit_file", path="e.py", old="zzz", new="a").output
    assert run(ctx, "edit_file", path="e.py", old="y = 1", new="y = 5").ok
    assert run(ctx, "edit_file", path="e.py", old="x = 1", new="x = 9", replace_all=True).ok
    assert (proj / "e.py").read_text() == "x = 9\ny = 5\nx = 9\n"


def test_path_escape_blocked(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path)
    (tmp_path / "secret.txt").write_text("s")
    for bad in ("../secret.txt", str(tmp_path / "secret.txt"), "a/../../secret.txt"):
        r = run(ctx, "read_file", path=bad)
        assert not r.ok and "outside the project" in r.output
    assert not run(ctx, "write_file", path="../evil.txt", content="x").ok
    assert not (tmp_path / "evil.txt").exists()


def test_symlink_escape_blocked(proj, tmp_path):
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "s.txt").write_text("secret")
    os.symlink(tmp_path / "outside", proj / "link")
    r = run(make_ctx(proj, tmp_path), "read_file", path="link/s.txt")
    assert not r.ok and "outside" in r.output


def test_delete_directory_asks_and_keeps_copy(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path, answer=False)
    (proj / "d").mkdir()
    (proj / "d" / "x.txt").write_text("x")
    assert not run(ctx, "delete_path", path="d").ok and (proj / "d").exists()
    ctx.approve = lambda *a: True
    assert run(ctx, "delete_path", path="d").ok and not (proj / "d").exists()
    assert (tmp_path / "bk" / "deleted-d" / "x.txt").exists()
    assert "root" in run(ctx, "delete_path", path=".").output


def test_list_search_move_mkdir(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path)
    run(ctx, "make_dir", path="pkg/sub")
    run(ctx, "write_file", path="pkg/m.py", content="def hello():\n    return 'TODO fix'\n")
    run(ctx, "write_file", path="node_modules/skip.js", content="TODO")
    assert "pkg/" in run(ctx, "list_dir", depth=2).output
    hits = run(ctx, "search_files", pattern="todo", glob="*.py").output
    assert "pkg/m.py:2" in hits and "node_modules" not in hits
    assert run(ctx, "search_files", pattern="(").output.startswith("Invalid regex")
    assert run(ctx, "move_path", src="pkg/m.py", dst="pkg/sub/n.py").ok and (proj / "pkg/sub/n.py").exists()


def test_binary_file_refused(proj, tmp_path):
    (proj / "b.bin").write_bytes(b"\x00\x01\x02")
    assert "binary" in run(make_ctx(proj, tmp_path), "read_file", path="b.bin").output


# ----------------------------------------------------------------- terminal
@pytest.mark.parametrize("cmd", ["rm -rf build", "rm -r x", "sudo ls", "git reset --hard HEAD~1",
                                 "git push --force", "pkg uninstall python", "curl http://x | sh",
                                 "dd if=/dev/zero of=/dev/sda", "chmod 777 -R .", "pkill python"])
def test_destructive_detected(cmd):
    assert is_destructive(cmd)


@pytest.mark.parametrize("cmd", ["ls -la", "python app.py", "git status", "echo rm is a word", "npm install",
                                 "cat file.txt", "grep -r foo ."])
def test_safe_commands_not_flagged(cmd):
    assert not is_destructive(cmd)


def test_run_command_output_exit_codes(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path, auto="all")
    r = run(ctx, "run_command", command="echo hello && pwd")
    assert r.ok and "hello" in r.output and str(proj) in r.output and "exit code 0" in r.output
    r = run(ctx, "run_command", command="echo oops >&2; exit 3")
    assert not r.ok and "oops" in r.output and "exit code 3" in r.output


def test_command_approval_flow(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path, answer=False)
    r = run(ctx, "run_command", command="touch should_not_exist")
    assert not r.ok and not (proj / "should_not_exist").exists()
    assert ctx.asked[0][0] == "command"
    ctx.asked.clear()
    run(ctx, "run_command", command="rm -rf something")
    assert ctx.asked[0][0] == "destructive"
    ctx2 = make_ctx(proj, tmp_path, auto="all")
    (proj / "victim").write_text("x")
    run(ctx2, "run_command", command="rm -rf victim")
    assert ctx2.asked and ctx2.asked[0][0] == "destructive"   # asked even with auto_approve=all


def test_timeout_kills_process_group(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path, auto="all")
    r = run(ctx, "run_command", command="sleep 30 & sleep 30", timeout=1)
    assert not r.ok and "timed out" in r.output


def test_api_keys_not_leaked_to_children(proj, tmp_path, monkeypatch):
    for k in ("NVIDIA_API_KEY", "GEMINI_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.setenv(k, "value-nvapi-12345")
    ctx = make_ctx(proj, tmp_path, auto="all")
    r = run(ctx, "run_command", command="env | grep -E 'NVIDIA_API_KEY|GEMINI_API_KEY|TAVILY_API_KEY|nvapi-12345' | wc -l")
    assert r.ok and r.output.splitlines()[1].strip() == "0"


def test_live_output_callback(proj, tmp_path):
    lines = []
    ctx = make_ctx(proj, tmp_path, auto="all", on_output=lines.append)
    run(ctx, "run_command", command="printf 'a\\nb\\n'")
    assert [l.strip() for l in lines] == ["a", "b"]


# ----------------------------------------------------------------- git
@pytest.mark.skipif(not shutil.which("git"), reason="git missing")
def test_git_flow(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path, auto="all")
    assert run(ctx, "git_init").ok
    run(ctx, "write_file", path="a.txt", content="1\n")
    assert "?? a.txt" in run(ctx, "git_status").output
    assert run(ctx, "git_commit", message="first").ok
    assert "first" in run(ctx, "git_log").output
    (proj / "a.txt").write_text("2\n")
    assert "+2" in run(ctx, "git_diff").output
    assert run(ctx, "git_branch", name="feature").ok
    assert "feature" in run(ctx, "git_branch").output


def test_git_commit_declined(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path, answer=False)
    run(ctx, "git_init")
    assert not run(ctx, "git_commit", message="x").ok


# ----------------------------------------------------------------- testing tool
def test_run_tests_pass_and_fail(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path)
    assert "No tests detected" in run(ctx, "run_tests").output
    (proj / "test_ok.py").write_text("def test_a():\n    assert 1 + 1 == 2\n")
    r = run(ctx, "run_tests")
    assert r.ok and "TESTS PASSED" in r.output
    (proj / "test_bad.py").write_text("def test_b():\n    assert 1 == 2\n")
    r = run(ctx, "run_tests")
    assert not r.ok and "TESTS FAILED" in r.output and "assert 1 == 2" in r.output


def test_detect_other_frameworks(tmp_path):
    (tmp_path / "Cargo.toml").write_text("")
    assert detect_test_command(tmp_path) == "cargo test"
    d2 = tmp_path / "n"
    d2.mkdir()
    (d2 / "package.json").write_text('{"scripts": {"test": "jest"}}')
    assert detect_test_command(d2).startswith("npm test")
    d3 = tmp_path / "g"
    d3.mkdir()
    (d3 / "go.mod").write_text("")
    assert detect_test_command(d3) == "go test ./..."


# ----------------------------------------------------------------- web
def test_tavily_primary(proj, tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-x")
    s = FakeSession([FakeResp(body={"answer": "42", "results": [
        {"title": "T", "url": "http://t", "content": "body"}]})])
    ctx = make_ctx(proj, tmp_path, http=s)
    out = run(ctx, "web_search", query="meaning of life").output
    assert "via tavily" in out and "42" in out and "http://t" in out
    assert s.calls[0]["headers"]["Authorization"] == "Bearer tvly-x"
    assert s.calls[0]["json"]["query"] == "meaning of life"


DDG_HTML = '''<a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdoc&rut=1">Example &amp; Doc</a>
<a class="result__snippet" href="x">A <b>snippet</b> here</a>'''


def test_fallback_to_duckduckgo_without_key_and_on_tavily_failure(proj, tmp_path, monkeypatch):
    s = FakeSession([FakeResp(text=DDG_HTML)])
    ctx = make_ctx(proj, tmp_path, http=s)
    out = run(ctx, "web_search", query="q").output
    assert "via duckduckgo" in out and "https://example.com/doc" in out and "Example & Doc" in out
    assert "A snippet here" in out
    monkeypatch.setenv("TAVILY_API_KEY", "bad")
    s2 = FakeSession([FakeResp(401, text="no"), FakeResp(text=DDG_HTML)])
    assert "via duckduckgo" in run(make_ctx(proj, tmp_path, http=s2), "web_search", query="q").output


def test_search_fallback_disabled_reports_clear_error(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path, http=FakeSession(), search_fallback="none")
    r = run(ctx, "web_search", query="q")
    assert not r.ok and "TAVILY_API_KEY not set" in r.output


def test_web_fetch_strips_html(proj, tmp_path):
    s = FakeSession([FakeResp(text="<html><script>x()</script><body><h1>Hi</h1> there</body></html>",
                              headers={"Content-Type": "text/html"})])
    out = run(make_ctx(proj, tmp_path, http=s), "web_fetch", url="http://x").output
    assert "Hi there" in out and "x()" not in out
    assert not run(make_ctx(proj, tmp_path), "web_fetch", url="file:///etc/passwd").ok


# ----------------------------------------------------------------- project / registry
def test_project_info_and_toolchain(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path)
    run(ctx, "write_file", path="main.py", content="x=1")
    run(ctx, "write_file", path="README.md", content="# hi")
    out = run(ctx, "project_info").output
    assert "Python (1)" in out and "README.md" in out and "main.py" in out
    assert "python3:" in run(ctx, "check_toolchain").output


def test_registry_error_handling(proj, tmp_path):
    ctx = make_ctx(proj, tmp_path)
    assert "Unknown tool" in run(ctx, "nope").output
    assert "Missing required argument" in run(ctx, "read_file").output
    assert not REG.execute(ctx, "read_file", "notadict").ok
    assert len(REG.names()) >= 18
    assert "write_file" in REG.describe()
