"""SQLite persistence: chats, projects, tasks, agent runs, preferences."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    path TEXT NOT NULL,
    description TEXT DEFAULT '',
    created_at REAL NOT NULL,
    last_opened REAL
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER REFERENCES projects(id) ON DELETE SET NULL,
    title TEXT DEFAULT '',
    provider TEXT, model TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER REFERENCES sessions(id) ON DELETE CASCADE,
    project_id INTEGER REFERENCES projects(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    position INTEGER DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER REFERENCES sessions(id) ON DELETE CASCADE,
    step INTEGER, kind TEXT, name TEXT,
    input TEXT, output TEXT, ok INTEGER,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS preferences (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS processes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    command TEXT NOT NULL,
    cwd TEXT,
    pid INTEGER,
    ident TEXT,
    log_path TEXT,
    status TEXT NOT NULL DEFAULT 'stopped',
    started_at REAL,
    stopped_at REAL,
    UNIQUE(project_id, name)
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
CREATE INDEX IF NOT EXISTS idx_runs_session ON agent_runs(session_id);
CREATE INDEX IF NOT EXISTS idx_tasks_session ON tasks(session_id);
"""


class Database:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        if self.path != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")      # survives an app kill mid-write
            self.conn.execute("PRAGMA synchronous = NORMAL")
        self.init()

    # Columns added after 1.0.0; old databases gain them in place, existing rows are untouched.
    MAX_RUNS = 5000
    ADDED_COLUMNS = (("messages", "extra", "TEXT"), ("tasks", "detail", "TEXT"), ("tasks", "note", "TEXT"))

    def init(self) -> None:
        with self._lock:
            self.conn.executescript(SCHEMA)
            for table, column, kind in self.ADDED_COLUMNS:
                have = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
                if column not in have:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def _all(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def _one(self, sql: str, params: tuple = ()) -> dict | None:
        rows = self._all(sql, params)
        return rows[0] if rows else None

    # ---- preferences
    def get_pref(self, key: str) -> str | None:
        r = self._one("SELECT value FROM preferences WHERE key=?", (key,))
        return r["value"] if r else None

    def set_pref(self, key: str, value: str) -> None:
        self._exec("INSERT INTO preferences(key,value) VALUES(?,?) "
                   "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    # ---- projects
    def create_project(self, name: str, path: str, description: str = "") -> int:
        now = time.time()
        cur = self._exec("INSERT INTO projects(name,path,description,created_at,last_opened) "
                         "VALUES(?,?,?,?,?)", (name, path, description, now, now))
        return int(cur.lastrowid)

    def get_project(self, ident: int | str) -> dict | None:
        if isinstance(ident, int) or str(ident).isdigit():
            return self._one("SELECT * FROM projects WHERE id=?", (int(ident),))
        return self._one("SELECT * FROM projects WHERE name=?", (ident,))

    def list_projects(self) -> list[dict]:
        return self._all("SELECT * FROM projects ORDER BY COALESCE(last_opened,created_at) DESC")

    def touch_project(self, project_id: int) -> None:
        self._exec("UPDATE projects SET last_opened=? WHERE id=?", (time.time(), project_id))

    def rename_project(self, project_id: int, new_name: str) -> None:
        self._exec("UPDATE projects SET name=? WHERE id=?", (new_name, project_id))

    def delete_project(self, project_id: int) -> None:
        """Removes only the database record; files on disk are untouched."""
        self._exec("DELETE FROM projects WHERE id=?", (project_id,))

    # ---- sessions & messages
    def create_session(self, project_id: int | None, provider: str, model: str, title: str = "") -> int:
        now = time.time()
        cur = self._exec("INSERT INTO sessions(project_id,title,provider,model,created_at,updated_at) "
                         "VALUES(?,?,?,?,?,?)", (project_id, title, provider, model, now, now))
        return int(cur.lastrowid)

    def get_session(self, session_id: int) -> dict | None:
        return self._one("SELECT * FROM sessions WHERE id=?", (session_id,))

    def list_sessions(self, project_id: int | None = None, limit: int = 50) -> list[dict]:
        sql = ("SELECT s.*, p.name AS project_name, "
               "(SELECT COUNT(*) FROM messages m WHERE m.session_id=s.id) AS n_messages "
               "FROM sessions s LEFT JOIN projects p ON p.id=s.project_id ")
        params: tuple = ()
        if project_id is not None:
            sql += "WHERE s.project_id=? "
            params = (project_id,)
        sql += "ORDER BY s.updated_at DESC LIMIT ?"
        return self._all(sql, params + (limit,))

    def latest_session(self, project_id: int | None) -> dict | None:
        if project_id is None:
            return self._one("SELECT * FROM sessions WHERE project_id IS NULL ORDER BY updated_at DESC LIMIT 1")
        return self._one("SELECT * FROM sessions WHERE project_id=? ORDER BY updated_at DESC LIMIT 1",
                         (project_id,))

    def set_session_title(self, session_id: int, title: str) -> None:
        self._exec("UPDATE sessions SET title=? WHERE id=?", (title[:80], session_id))

    def delete_session(self, session_id: int) -> None:
        self._exec("DELETE FROM sessions WHERE id=?", (session_id,))

    def add_message(self, session_id: int, role: str, content: str, extra: dict | None = None) -> int:
        now = time.time()
        blob = json.dumps(extra, default=str) if extra else None
        cur = self._exec("INSERT INTO messages(session_id,role,content,created_at,extra) VALUES(?,?,?,?,?)",
                         (session_id, role, content, now, blob))
        self._exec("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))
        return int(cur.lastrowid)

    def get_messages(self, session_id: int, limit: int | None = None) -> list[dict]:
        if limit:
            rows = self._all("SELECT * FROM (SELECT * FROM messages WHERE session_id=? "
                             "ORDER BY id DESC LIMIT ?) ORDER BY id", (session_id, limit))
        else:
            rows = self._all("SELECT * FROM messages WHERE session_id=? ORDER BY id", (session_id,))
        for r in rows:
            try:
                r["extra"] = json.loads(r["extra"]) if r.get("extra") else None
            except ValueError:
                r["extra"] = None
        return rows

    # ---- tasks
    def replace_tasks(self, session_id: int, project_id: int | None, tasks: list) -> list[int]:
        """tasks: titles, or dicts with 'title' plus details (acceptance, files, verify, depends_on) and status."""
        now = time.time()
        with self._lock:
            self.conn.execute("DELETE FROM tasks WHERE session_id=?", (session_id,))
            ids = []
            for i, t in enumerate(tasks):
                item = {"title": t} if isinstance(t, str) else dict(t)
                title, status = item.pop("title"), item.pop("status", "pending")
                note = item.pop("note", None)
                cur = self.conn.execute(
                    "INSERT INTO tasks(session_id,project_id,title,status,position,created_at,updated_at,detail,note) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (session_id, project_id, title, status, i, now, now, json.dumps(item) if item else None, note))
                ids.append(int(cur.lastrowid))
            self.conn.commit()
        return ids

    def list_tasks(self, session_id: int) -> list[dict]:
        return self._all("SELECT * FROM tasks WHERE session_id=? ORDER BY position", (session_id,))

    def update_task(self, task_id: int, status: str, note: str | None = None) -> None:
        self._exec("UPDATE tasks SET status=?, note=COALESCE(?, note), updated_at=? WHERE id=?",
                   (status, note, time.time(), task_id))

    # ---- agent runs
    def log_run(self, session_id: int, step: int, kind: str, name: str,
                input_data, output: str, ok: bool) -> None:
        inp = input_data if isinstance(input_data, str) else json.dumps(input_data, default=str)
        self._exec("INSERT INTO agent_runs(session_id,step,kind,name,input,output,ok,created_at) "
                   "VALUES(?,?,?,?,?,?,?,?)",
                   (session_id, step, kind, name, inp[:4000], (output or "")[:8000], int(ok), time.time()))
        # The tool log is for /history, not memory: cap it so the database stays small on a phone.
        self._exec("DELETE FROM agent_runs WHERE id <= (SELECT MAX(id) FROM agent_runs) - ?", (self.MAX_RUNS,))

    def list_runs(self, session_id: int, limit: int = 100) -> list[dict]:
        return self._all("SELECT * FROM agent_runs WHERE session_id=? ORDER BY id DESC LIMIT ?",
                         (session_id, limit))

    # ---- background processes
    def get_process(self, project_id: int | None, name: str) -> dict | None:
        return self._one("SELECT * FROM processes WHERE project_id IS ? AND name=?", (project_id, name))

    def list_processes(self, project_id: int | None = None, all_projects: bool = False) -> list[dict]:
        if all_projects:
            return self._all("SELECT * FROM processes ORDER BY name")
        return self._all("SELECT * FROM processes WHERE project_id IS ? ORDER BY name", (project_id,))

    def upsert_process(self, project_id: int | None, name: str, command: str, cwd: str, log_path: str) -> dict:
        if self.get_process(project_id, name):
            self._exec("UPDATE processes SET command=?, cwd=?, log_path=? WHERE project_id IS ? AND name=?",
                       (command, cwd, log_path, project_id, name))
        else:
            self._exec("INSERT INTO processes(project_id,name,command,cwd,log_path) VALUES(?,?,?,?,?)",
                       (project_id, name, command, cwd, log_path))
        return self.get_process(project_id, name)

    def set_process_running(self, process_id: int, pid: int, ident: str) -> None:
        self._exec("UPDATE processes SET pid=?, ident=?, status='running', started_at=?, stopped_at=NULL WHERE id=?",
                   (pid, ident, time.time(), process_id))

    def set_process_stopped(self, process_id: int) -> None:
        self._exec("UPDATE processes SET status='stopped', stopped_at=? WHERE id=?", (time.time(), process_id))

    def delete_process(self, process_id: int) -> None:
        self._exec("DELETE FROM processes WHERE id=?", (process_id,))
