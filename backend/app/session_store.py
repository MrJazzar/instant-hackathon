"""Persistent SQLite storage for conversation sessions."""
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
import sqlite3


class SessionStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'New session',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id)"
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def ensure_session(self, session_id: str) -> None:
        now = self._now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO sessions(session_id, title, created_at, updated_at)
                VALUES (?, 'New session', ?, ?)
                """,
                (session_id, now, now),
            )

    def save_turn(self, session_id: str, question: str, answer: str) -> None:
        now = self._now()
        self.ensure_session(session_id)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO messages(session_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
                (session_id, question, now),
            )
            connection.execute(
                "INSERT INTO messages(session_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
                (session_id, answer, now),
            )
            connection.execute(
                """
                UPDATE sessions
                SET title = CASE WHEN title = 'New session' THEN ? ELSE title END,
                    updated_at = ?
                WHERE session_id = ?
                """,
                (question[:80], now, session_id),
            )

    def get_messages(self, session_id: str, limit: int | None = None) -> list[dict]:
        query = "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id"
        parameters: tuple = (session_id,)
        if limit is not None:
            query = """
                SELECT role, content FROM (
                    SELECT id, role, content FROM messages
                    WHERE session_id = ? ORDER BY id DESC LIMIT ?
                ) ORDER BY id
            """
            parameters = (session_id, limit)
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    def list_sessions(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT s.session_id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_session(self, session_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            connection.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
