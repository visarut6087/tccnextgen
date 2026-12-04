import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS uploads (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
                    cues INTEGER NOT NULL, issues INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, parameters TEXT NOT NULL,
                    status TEXT NOT NULL, updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    episode TEXT NOT NULL, position INTEGER NOT NULL, translation TEXT NOT NULL,
                    decision TEXT NOT NULL, updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (episode, position)
                );
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            with db:
                yield db
        finally:
            db.close()

    def read(self, statement, values=()):
        with self.connection() as db:
            return [dict(row) for row in db.execute(statement, values)]

    def write(self, statement, values=()):
        with self.connection() as db:
            cursor = db.execute(statement, values)
            db.commit()
            return cursor.rowcount

    def one(self, statement, values=()):
        rows = self.read(statement, values)
        return rows[0] if rows else None

    def claim(self, job, kind, parameters):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM jobs WHERE status IN ('running', 'pausing', 'cancelling')").fetchone():
                db.rollback()
                return False
            db.execute("""
                INSERT INTO jobs (id,kind,parameters,status) VALUES (?,?,?,'running')
                ON CONFLICT(id) DO UPDATE SET status='running', updated=CURRENT_TIMESTAMP
            """, (job, kind, json.dumps(parameters)))
            db.commit()
            return True
