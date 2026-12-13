# CodeDroid — Build. Execute. Evolve.

An autonomous AI coding agent that runs **inside Android Termux** (no root, no APK, no web UI).
Monochrome Rich/Prompt Toolkit terminal interface, NVIDIA NIM + Google Gemini providers, SQLite memory.

## Quick start (Termux)

```bash
pkg install -y git
git clone <this repo> codedroid && cd codedroid   # or copy the folder
./install.sh          # installs python/git, dependencies, .env, database, `codedroid` launcher
python codedroid.py   # launch
```

### Manual install
```bash
pkg update && pkg install -y python git       # optional toolchains: nodejs clang make
pip install -r requirements.txt
cp .env.example .env && chmod 600 .env        # then add your keys
python codedroid.py --init-db                 # optional; the DB is also created on first launch
python codedroid.py
```
Everything is pure Python (rich, prompt_toolkit, requests), so no compilation is needed on Termux.

## API keys
Set `NVIDIA_API_KEY`, `GEMINI_API_KEY`, `TAVILY_API_KEY` in the environment, in `./.env`, or in the app via
**Settings → API keys** (saved to `~/.codedroid/.env`, chmod 600). Real environment variables win over files.
Keys are never hardcoded, never stored in the database, never printed, and are removed from the environment of
commands the agent runs. Optional `NVIDIA_BASE_URL` / `GEMINI_BASE_URL` point to a self-hosted NIM or proxy.

## Using it
The home screen is a black-and-white banner with a 2x2 menu under it (arrow keys / `h j k l`, Enter,
or tap a button; Esc = back). Every other menu is a grid of square buttons, three to a row:

```
┌─ MENU ─────────────┬────────────────────┐
│     [1] Chat       │    [2] Projects    │
├────────────────────┼────────────────────┤
│    [3] Settings    │      [4] Exit      │
└────────────────────┴────────────────────┘
```
- **Chat** — `＋ New chat` plus your old chats (they live in a hidden *scratch* workspace); `⌕ All conversations` shows every project's sessions.
- **Projects** — `＋ New project` plus your old projects. Opening one swaps the menu to **Sessions · Files · Settings · Back**:
  *Sessions* = new/old sessions, *Files* = browse, view and edit (uses `$EDITOR`, falls back to nano/vim), *Settings* = project info, git, tests, processes, rename, remove.
- **Settings** (global) — AI provider, AI model, API keys, web search, agent/UI options, reset, hard reset, help.

**Navigation:** every list has a touch button row, `← Back` (and `⌂ Home` inside a section); text prompts have `✗ Cancel`;
the chat toolbar has `← Back · ⌂ Home · ? Help`. Keyboard: Esc / ← / Backspace. *Settings → Touch buttons* turns them off.

**Chat boxes:** your message sits in a dark-blue box, each stretch of agent work in a sky-blue one:

```
▶ Working... • 4 steps • 2 tool calls ● 1m 12sec        (live)
▼ Worked • 4 steps • 2 tool calls ● 1m 12sec
  ▶ Thought ▪ 3 sec
  ▶ used tool web_search ▪ 2 sec
  ▶ used tool write_file ▪ 1 sec
  I have finished the README. Next I will do the tests.
```
The agent's message closes its box (`Working...` → `Worked`); further work opens the next box. Tap a header
(or use ↑/↓ + Enter, `a` / `F6` for all) to open or close it. Boxes of the latest run stay tappable above the prompt;
older ones are in the scrollback, and `/expand` reprints the last run fully open. **Ctrl+C** cancels the run
(a second press detaches).

**Effort:** type `//` for the effort list (low / medium / high / max), `//high` to set it, `/effort` also works.
*Settings → Default effort* sets the default. Effort steers the agent through its instructions and planning
(low skips the planning step); it does not send provider-specific reasoning parameters.

In a session just describe the task. CodeDroid plans subtasks, inspects the project, writes/edits files, runs
commands and tests, reads errors, fixes and retries, then reports. **Ctrl+C** cancels a run.

| Command | Purpose |
|---|---|
| `/help` `/status` `/tasks` | help, current provider/model/project, plan progress |
| `/model [id]` `/provider [name]` | switch (menu, or direct/manual ID) |
| `/project [list\|new <n>\|open <n>\|info]` | project management |
| `/search <query>` | web search (Tavily, DuckDuckGo fallback) |
| `/test` `/git` | run tests / git status |
| `/ps` `/start <name>` `/stop <name\|all>` `/logs <name>` | background processes (servers, bots) |
| `/history` `/settings` `/new` `/clear` `/menu` `/quit` | |

Shortcuts at the chat prompt: F1 help · F2 model · F3 provider · F4 project · F5 history · F10 menu · Ctrl+L clear · Ctrl+D leave.

## Safety model
- All file access is confined to the project directory (including symlink escapes).
- Overwrites/edits show a **diff**, ask for approval, and copy the original to `~/.codedroid/backups/` first.
- Shell commands ask for approval by default. Destructive patterns (`rm -rf`, `sudo`, `git reset --hard`,
  `curl | sh`, …) **always** ask, even with auto-approve on. Deleted directories are copied to backups first.
- Loop limits: progress-based loop detection, consecutive-failure retry limit (3), per-command timeout (120 s,
  process group killed), optional step and time limits (both unlimited by default).
- Settings → `agent.auto_approve`: `off` (default) · `edits` · `all` (never skips destructive prompts).
- Detection of destructive commands is pattern-based and best-effort, not a sandbox. Review commands you approve.

## Layout
```
codedroid.py   entry point            core/       planner, orchestrator, executor, memory
providers/     nvidia, gemini, manager  tools/    filesystem, terminal, git, testing, web, project
interface/     app, ui, runner, theme, animations   database/  SQLite   config/  settings   tests/
```
Data lives in `~/.codedroid` (DB, backups, prompt history); projects in `~/codedroid-projects`
(override with `CODEDROID_HOME` / `CODEDROID_PROJECTS`).

### Background processes ("start the telegram bot")
The agent has `start_process`, `stop_process`, `restart_process`, `list_processes` and `process_logs`. Processes run
detached with a log file, are remembered in the database (so "stop the bot" still works after restarting CodeDroid),
and are shown in *Projects → (project) → Settings → Background processes*. Starting one needs approval unless auto-approve is `all`.

### Other behaviour
- **Reasoning** from models that expose it (`<think>` tags, NVIDIA `reasoning_content`, Gemini 2.5+ thoughts) is shown
  as dim `┆` lines; toggle with *Settings → Show reasoning*. It is never stored in conversation memory.
- **Steps are unlimited by default** (`0`). Set any whole number in *Settings → Max steps per task*. *Max reply tokens*
  (default 8192) prevents long files being cut off mid tool call; if a reply is truncated the agent is told to split the work
  (`append_file`) and retries.
- **Retries** (*Settings → Retries after failures*, default 3, applied immediately) cover API calls as well as tool
  and format failures: network errors, 429s, 5xx, error events and streams that drop or end early are retried with
  backoff. A reply that fails midway restarts from scratch and the partial text is discarded. Auth errors and bad
  requests are never retried.
- **Multi-line paste** stays one message: line breaks inside a paste do not submit. Typed Enter sends; `Alt+Enter`
  or `Ctrl+J` inserts a newline.
- **Greetings and simple questions** ("hi") get a plain answer, no plan or tools.
- **API keys saved in Settings persist** across restarts (`~/.codedroid/.env`; empty values in a template `.env` no longer hide them).
- **Hard reset**: *Settings → Hard reset* or `python codedroid.py --hard-reset`. Securely overwrites then deletes the data
  folder (settings, keys, history, backups) and the projects folder; there is no trash. Requires typing `RESET`;
  refuses to touch your home folder, `/`, or the program folder.

## Tests and what they prove
```bash
python -m pytest -q
```
The suite covers the database, settings, tools, agent loop, every menu entry and every slash command.
**Provider integrations are tested only against mocked HTTP responses** (request shape, SSE streaming, model
listing, 401/429/5xx handling, retries). They have **not** been exercised against the live NVIDIA or Gemini
services, because no credentials were available. The default model IDs are reasonable guesses; use
*Settings → AI model* to discover what your key can access. Tavily was likewise tested with mocks only.

The agent uses native function calling for model families that support it, and falls back to fenced `tool` JSON
blocks for other models, or when the endpoint rejects tools (remembered per model).

## How the agent loop works
`request -> plan -> context -> model -> tool calls -> execute -> judge progress -> verify -> finish`

- **Progress** (`core/progress.py`): calls are classified as inspect / modify / execute / verify. Any repeated
  (call, result) since the last change is noticed, including A,B,C,A,B,C. Repeats are refused, then the run stops.
  Too many reads without a change tells the model to implement.
- **Context** (`core/context.py`): a per-model token budget (estimated from character counts). Old results are
  collapsed only when space runs out, tool calls stay paired with results, and your current request is pinned.
  Re-reading an unchanged section that is still visible returns a one-line notice; files are re-hashed every time.
- **Completion**: `finish` is checked against what actually ran. Untested, failing or unchanged work is labelled as
  such and its tasks stay open. "Verified" means a test or run succeeded after the last change, not that it covers
  everything.
- **Secrets**: `.env` values are masked, key files need approval, known key shapes are redacted from tool output.
  This is best-effort pattern matching.

| Setting | Values | Default |
|---|---|---|
| `agent.tool_mode` | `auto` / `native` / `text` | `auto` |
| `agent.context_tokens` | history budget, 0 = automatic (max 48k) | `0` |
| `agent.max_minutes` | 0 = no limit | `0` |

Existing databases gain the new columns automatically; no data is rewritten.

**Live check:** `python scripts/live_check.py` runs a small real task against each provider you have a key for,
in a throwaway folder, and prints a report without keys. Add `nvidia` or `gemini`, and `--model <id>`, to narrow it.

## Troubleshooting
- *"X_API_KEY is not set"* → add the key (Settings → API keys).
- Colours/animations off → Settings → `ui.animations`, or `python codedroid.py --no-anim`.
- Missing compiler/runtime → `pkg install clang nodejs …`; the agent can check with `check_toolchain`.
