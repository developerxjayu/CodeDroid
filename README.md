# CodeDroid — Build. Execute. Evolve.

An autonomous AI coding agent that runs **inside Android Termux** (no root, no APK, no web UI).
Cyberpunk Rich/Prompt Toolkit terminal interface, NVIDIA NIM + Google Gemini providers, SQLite memory.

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
Main menu (↑/↓ or `j`/`k`, Enter, number keys, Esc/`q` = back): New Coding Session · Create Project · Open Project ·
Select AI Provider · Select AI Model · Web Research · Project Manager · Conversation History · Settings · Help · Exit.

In a session just describe the task. CodeDroid plans subtasks, inspects the project, writes/edits files, runs
commands and tests, reads errors, fixes and retries, then reports. **Ctrl+C** cancels a run.

| Command | Purpose |
|---|---|
| `/help` `/status` `/tasks` | help, current provider/model/project, plan progress |
| `/model [id]` `/provider [name]` | switch (menu, or direct/manual ID) |
| `/project [list\|new <n>\|open <n>\|info]` | project management |
| `/search <query>` | web search (Tavily, DuckDuckGo fallback) |
| `/test` `/git` | run tests / git status |
| `/history` `/settings` `/new` `/clear` `/menu` `/quit` | |

Shortcuts at the chat prompt: F1 help · F2 model · F3 provider · F4 project · F5 history · F10 menu · Ctrl+L clear · Ctrl+D leave.

## Safety model
- All file access is confined to the project directory (including symlink escapes).
- Overwrites/edits show a **diff**, ask for approval, and copy the original to `~/.codedroid/backups/` first.
- Shell commands ask for approval by default. Destructive patterns (`rm -rf`, `sudo`, `git reset --hard`,
  `curl | sh`, …) **always** ask, even with auto-approve on. Deleted directories are copied to backups first.
- Loop limits: max steps (25), consecutive-failure retry limit (3), per-command timeout (120 s, process group killed).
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

## Tests and what they prove
```bash
python -m pytest -q
```
The suite covers the database, settings, tools, agent loop, every menu entry and every slash command.
**Provider integrations are tested only against mocked HTTP responses** (request shape, SSE streaming, model
listing, 401/429/5xx handling, retries). They have **not** been exercised against the live NVIDIA or Gemini
services, because no credentials were available. The default model IDs are reasonable guesses; use
*Select AI Model* to discover what your key can access. Tavily was likewise tested with mocks only.

The agent uses a text protocol (fenced `tool` JSON blocks) rather than native function calling, so any chat model
works, but weaker models may format calls poorly; malformed calls are fed back and retried within the retry limit.

## Troubleshooting
- *"X_API_KEY is not set"* → add the key (Settings → API keys).
- Colours/animations off → Settings → `ui.animations`, or `python codedroid.py --no-anim`.
- Missing compiler/runtime → `pkg install clang nodejs …`; the agent can check with `check_toolchain`.
