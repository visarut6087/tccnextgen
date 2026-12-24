"""Local SQLite store for DramaRAG Agentic Studio (isolated from frozen research DB)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS glossary (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    series      TEXT NOT NULL DEFAULT 'default',
    zh          TEXT NOT NULL,
    th          TEXT NOT NULL,
    entity_type TEXT NOT NULL DEFAULT 'character', -- character | organization | location | term
    policy      TEXT NOT NULL DEFAULT 'transliterate', -- transliterate | translate | keep
    notes       TEXT NOT NULL DEFAULT '',
    source      TEXT NOT NULL DEFAULT 'manual', -- manual | excel | prepass | batch
    locked      INTEGER NOT NULL DEFAULT 1,
    updated_at  TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    UNIQUE(series, zh)
);

CREATE TABLE IF NOT EXISTS jobs (
    id             TEXT PRIMARY KEY,
    series         TEXT NOT NULL DEFAULT 'default',
    input_file     TEXT NOT NULL,
    output_file    TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'idle', -- idle | prepass | running | paused | complete | error | cancelled
    stage          TEXT NOT NULL DEFAULT '',
    parameters     TEXT NOT NULL DEFAULT '{}',
    total_cues     INTEGER NOT NULL DEFAULT 0,
    completed_cues INTEGER NOT NULL DEFAULT 0,
    flagged_cues   INTEGER NOT NULL DEFAULT 0,
    critic_calls   INTEGER NOT NULL DEFAULT 0,
    prompt_tokens  INTEGER NOT NULL DEFAULT 0,
    comp_tokens    INTEGER NOT NULL DEFAULT 0,
    started_at     REAL,
    elapsed_sec    REAL NOT NULL DEFAULT 0,
    eta_sec        REAL,
    last_error     TEXT,
    updated_at     TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE TABLE IF NOT EXISTS scenes (
    job_id       TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    scene_index  INTEGER NOT NULL,
    start_pos    INTEGER NOT NULL,
    end_pos      INTEGER NOT NULL,
    start_ms     INTEGER NOT NULL,
    end_ms       INTEGER NOT NULL,
    location     TEXT NOT NULL DEFAULT '',
    event        TEXT NOT NULL DEFAULT '',
    emotion      TEXT NOT NULL DEFAULT '',
    thinking_raw TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (job_id, scene_index)
);

CREATE TABLE IF NOT EXISTS job_cues (
    job_id       TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    position     INTEGER NOT NULL,
    cue_id       INTEGER NOT NULL,
    start_ms     INTEGER NOT NULL,
    end_ms       INTEGER NOT NULL,
    scene_index  INTEGER NOT NULL DEFAULT 0,
    source_zh    TEXT NOT NULL,
    draft_th     TEXT NOT NULL DEFAULT '',
    final_th     TEXT NOT NULL DEFAULT '',
    status       TEXT NOT NULL DEFAULT 'pending', -- pending | done | edited | error
    flags        TEXT NOT NULL DEFAULT '[]',
    glossary_hit TEXT NOT NULL DEFAULT '[]',
    critic_used  INTEGER NOT NULL DEFAULT 0,
    latency_ms   REAL NOT NULL DEFAULT 0,
    prompt_tok   INTEGER NOT NULL DEFAULT 0,
    comp_tok     INTEGER NOT NULL DEFAULT 0,
    user_edited  INTEGER NOT NULL DEFAULT 0,
    updated_at   TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    PRIMARY KEY (job_id, position)
);

CREATE INDEX IF NOT EXISTS idx_glossary_series ON glossary(series, locked);
CREATE INDEX IF NOT EXISTS idx_job_cues_status ON job_cues(job_id, status);
CREATE INDEX IF NOT EXISTS idx_job_cues_updated ON job_cues(job_id, updated_at DESC);
"""


class StudioDB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=20, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [dict(r) for r in db.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def execute(self, sql: str, params: tuple = ()) -> int:
        with self.connect() as db:
            cur = db.execute(sql, params)
            return cur.rowcount

    def upsert_glossary(
        self,
        series: str,
        zh: str,
        th: str,
        entity_type: str = "character",
        policy: str = "transliterate",
        notes: str = "",
        source: str = "manual",
        locked: int = 1,
        overwrite_locked: bool = True,
    ) -> str:
        """Insert or update a glossary entry. Respects locked DB entries unless overwrite_locked=True."""
        zh, th = zh.strip(), th.strip()
        if not zh or not th:
            return "skipped"
        existing = self.one("SELECT id, locked, source FROM glossary WHERE series=? AND zh=?", (series, zh))
        if existing:
            if existing["locked"] and not overwrite_locked:
                return "kept_locked"
            self.execute(
                """UPDATE glossary SET th=?, entity_type=?, policy=?, notes=?, source=?, locked=?,
                   updated_at=datetime('now','localtime') WHERE id=?""",
                (th, entity_type, policy, notes, source, int(locked), existing["id"]),
            )
            return "updated"
        self.execute(
            """INSERT INTO glossary (series, zh, th, entity_type, policy, notes, source, locked)
               VALUES (?,?,?,?,?,?,?,?)""",
            (series, zh, th, entity_type, policy, notes, source, int(locked)),
        )
        return "inserted"

    def get_glossary(self, series: str = "default") -> list[dict[str, Any]]:
        return self.query(
            """SELECT * FROM glossary WHERE series=?
               ORDER BY locked DESC,
               CASE source WHEN 'manual' THEN 1 WHEN 'excel' THEN 2 WHEN 'prepass' THEN 3 ELSE 4 END,
               zh ASC""",
            (series,),
        )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        row = self.one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if row:
            row["parameters"] = json.loads(row["parameters"] or "{}")
        return row
