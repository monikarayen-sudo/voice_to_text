"""SQLite persistence: jobs, files, segments, speakers, reports, errors, eval."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .models import FileRecord, FileStatus, JobRecord, Segment
from .storage import now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  started_at TEXT, finished_at TEXT,
  status TEXT NOT NULL,
  source TEXT NOT NULL,
  input_count INTEGER NOT NULL DEFAULT 0,
  succeeded INTEGER NOT NULL DEFAULT 0,
  failed INTEGER NOT NULL DEFAULT 0,
  cancelled INTEGER NOT NULL DEFAULT 0,
  config_json TEXT NOT NULL DEFAULT '{}',
  notes TEXT
);

CREATE TABLE IF NOT EXISTS files (
  id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL REFERENCES jobs(id),
  original_name TEXT NOT NULL,
  stored_path TEXT NOT NULL,
  sha256 TEXT,
  size_bytes INTEGER,
  duration_s REAL,
  container TEXT, audio_codec TEXT,
  status TEXT NOT NULL,
  progress REAL NOT NULL DEFAULT 0,
  language TEXT, language_confidence REAL, mixed_language INTEGER NOT NULL DEFAULT 0,
  model TEXT, compute_type TEXT,
  processing_s REAL, rtf REAL, cost_usd REAL,
  error_type TEXT, error_message TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  file_id TEXT NOT NULL REFERENCES files(id),
  idx INTEGER NOT NULL,
  start_s REAL NOT NULL, end_s REAL NOT NULL,
  text TEXT NOT NULL,
  speaker TEXT,
  confidence REAL,
  avg_logprob REAL, no_speech_prob REAL, compression_ratio REAL,
  flags_json TEXT
);

CREATE TABLE IF NOT EXISTS speakers (
  file_id TEXT NOT NULL,
  label TEXT NOT NULL,
  first_seen_s REAL, speech_s REAL,
  PRIMARY KEY (file_id, label)
);

CREATE TABLE IF NOT EXISTS reports (
  file_id TEXT NOT NULL,
  report_id TEXT NOT NULL,
  format TEXT NOT NULL,
  path TEXT NOT NULL,
  bytes INTEGER,
  generated_at TEXT NOT NULL,
  pipeline_version TEXT NOT NULL,
  PRIMARY KEY (file_id, format)
);

CREATE TABLE IF NOT EXISTS errors (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT, file_id TEXT,
  stage TEXT NOT NULL,
  error_type TEXT NOT NULL,
  message TEXT NOT NULL,
  traceback TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
  id TEXT PRIMARY KEY, created_at TEXT,
  model TEXT, config_json TEXT, notes TEXT
);

CREATE TABLE IF NOT EXISTS eval_items (
  run_id TEXT, item_id TEXT, language TEXT, reference_path TEXT,
  hypothesis TEXT, wer REAL, cer REAL, lid_correct INTEGER,
  rtf REAL, processing_s REAL, cost_usd REAL,
  PRIMARY KEY (run_id, item_id)
);

CREATE INDEX IF NOT EXISTS idx_files_job ON files(job_id);
CREATE INDEX IF NOT EXISTS idx_segments_file ON segments(file_id);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---- jobs ----
    def create_job(self, job: JobRecord, config_json: str = "{}") -> None:
        self.conn.execute(
            "INSERT INTO jobs (id, created_at, status, source, input_count, config_json) "
            "VALUES (?,?,?,?,?,?)",
            (job.id, now_iso(), job.status.value, job.source, job.input_count, config_json),
        )
        self.conn.commit()

    def update_job(self, job_id: str, **fields: Any) -> None:
        self._update("jobs", "id", job_id, fields)

    def get_job(self, job_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()

    # ---- files ----
    def create_file(self, rec: FileRecord) -> None:
        now = now_iso()
        self.conn.execute(
            "INSERT INTO files (id, job_id, original_name, stored_path, sha256, size_bytes, "
            "duration_s, container, audio_codec, status, progress, language, language_confidence, "
            "mixed_language, model, compute_type, processing_s, rtf, cost_usd, error_type, "
            "error_message, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rec.id, rec.job_id, rec.original_name, rec.stored_path, rec.sha256,
                rec.size_bytes, rec.duration_s, rec.container, rec.audio_codec,
                rec.status.value, rec.progress, rec.language, rec.language_confidence,
                int(rec.mixed_language), rec.model, rec.compute_type, rec.processing_s,
                rec.rtf, rec.cost_usd, rec.error_type, rec.error_message, now, now,
            ),
        )
        self.conn.commit()

    def update_file(self, file_id: str, **fields: Any) -> None:
        if "status" in fields and isinstance(fields["status"], FileStatus):
            fields["status"] = fields["status"].value
        if "mixed_language" in fields:
            fields["mixed_language"] = int(fields["mixed_language"])
        fields["updated_at"] = now_iso()
        self._update("files", "id", file_id, fields)

    def get_file(self, file_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM files WHERE id=?", (file_id,)).fetchone()

    def files_for_job(self, job_id: str) -> list[sqlite3.Row]:
        return list(
            self.conn.execute("SELECT * FROM files WHERE job_id=? ORDER BY created_at", (job_id,))
        )

    def reset_interrupted(self) -> int:
        """Mark files left mid-flight (after a crash) as failed/retryable."""
        cur = self.conn.execute(
            "UPDATE files SET status=?, error_type='interrupted', "
            "error_message='process stopped before completion', updated_at=? "
            "WHERE status IN (?,?,?,?)",
            (
                FileStatus.failed.value, now_iso(),
                FileStatus.decoding.value, FileStatus.transcribing.value,
                FileStatus.diarizing.value, FileStatus.reporting.value,
            ),
        )
        self.conn.commit()
        return cur.rowcount

    # ---- segments ----
    def add_segments(self, file_id: str, segments: Iterable[Segment]) -> None:
        import json

        rows = [
            (
                file_id, s.idx, s.start_s, s.end_s, s.text, s.speaker, s.confidence,
                s.avg_logprob, s.no_speech_prob, s.compression_ratio, json.dumps(s.flags),
            )
            for s in segments
        ]
        self.conn.executemany(
            "INSERT INTO segments (file_id, idx, start_s, end_s, text, speaker, confidence, "
            "avg_logprob, no_speech_prob, compression_ratio, flags_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        self.conn.commit()

    # ---- reports ----
    def add_report(
        self, file_id: str, report_id: str, fmt: str, path: str, size: int, pipeline_version: str
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO reports (file_id, report_id, format, path, bytes, "
            "generated_at, pipeline_version) VALUES (?,?,?,?,?,?,?)",
            (file_id, report_id, fmt, path, size, now_iso(), pipeline_version),
        )
        self.conn.commit()

    # ---- errors ----
    def add_error(
        self, stage: str, error_type: str, message: str,
        job_id: str | None = None, file_id: str | None = None, traceback: str | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO errors (job_id, file_id, stage, error_type, message, traceback, "
            "created_at) VALUES (?,?,?,?,?,?,?)",
            (job_id, file_id, stage, error_type, message, traceback, now_iso()),
        )
        self.conn.commit()

    def errors_for_job(self, job_id: str) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM errors WHERE job_id=?", (job_id,)))

    # ---- helpers ----
    def _update(self, table: str, key: str, value: str, fields: dict[str, Any]) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.conn.execute(f"UPDATE {table} SET {cols} WHERE {key}=?", (*fields.values(), value))
        self.conn.commit()
