"""Batch runner: persistent job queue, per-file isolation, resume, error log."""

from __future__ import annotations

import csv
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .asr import AsrEngine
from .config import Config
from .db import Database
from .ingest import IngestError, fingerprint, store_upload, validate
from .logging import file_logger, get_logger
from .models import FileRecord, FileStatus, JobRecord, JobStatus
from .pipeline import PipelineError, transcribe_file
from .storage import new_id, now_iso

log = get_logger("batch")


@dataclass
class BatchResult:
    job_id: str
    total: int
    succeeded: int
    failed: int
    errors: list[dict] = field(default_factory=list)


def collect_inputs(paths: list[Path], recursive: bool = False) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            pattern = "**/*" if recursive else "*"
            files.extend(sorted(f for f in p.glob(pattern) if f.is_file()))
        elif p.is_file():
            files.append(p)
    return files


def run_batch(
    cfg: Config,
    inputs: list[Path],
    *,
    recursive: bool = False,
    allow_cloud: bool = False,
    language: str | None = None,
    resume_job: str | None = None,
) -> BatchResult:
    db = Database(cfg.data_dir / "app.sqlite3")
    candidate_files = collect_inputs(inputs, recursive) if not resume_job else []

    if resume_job:
        job = db.get_job(resume_job)
        if not job:
            raise SystemExit(f"job not found: {resume_job}")
        job_id = resume_job
    else:
        if not candidate_files:
            raise SystemExit("no input files found")
        job_id = new_id("job")
        db.create_job(JobRecord(id=job_id, source="cli", input_count=len(candidate_files)), config_json=cfg.model_dump_json())

    records = _prepare_files(cfg, db, job_id, candidate_files)
    if resume_job:
        records = _records_from_db(db, job_id)

    engine = AsrEngine(cfg)
    cancel = threading.Event()
    succeeded = failed = 0
    errors: list[dict] = []

    db.update_job(job_id, status=JobStatus.running.value, started_at=now_iso())

    for rec in records:
        if rec.status == FileStatus.done:
            succeeded += 1
            continue
        if rec.status == FileStatus.failed and rec.error_type:
            failed += 1
            errors.append({"file": rec.original_name, "stage": "ingest",
                           "error_type": rec.error_type, "message": rec.error_message or ""})
            db.add_error("ingest", rec.error_type, rec.error_message or "",
                         job_id=job_id, file_id=rec.id)
            log.error("failed: %s (%s)", rec.original_name, rec.error_message)
            continue
        try:
            transcribe_file(cfg, db, rec, language_override=language, allow_cloud=allow_cloud,
                            cancel=cancel, engine=engine)
            succeeded += 1
            log.info("done: %s", rec.original_name)
        except PipelineError as exc:
            failed += 1
            errors.append({"file": rec.original_name, "stage": exc.stage,
                           "error_type": exc.error_type, "message": exc.message})
            db.update_file(rec.id, status=FileStatus.failed, error_type=exc.error_type,
                           error_message=exc.message)
            db.add_error(exc.stage, exc.error_type, exc.message, job_id=job_id, file_id=rec.id)
            log.error("failed: %s (%s)", rec.original_name, exc.message)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            errors.append({"file": rec.original_name, "stage": "batch",
                           "error_type": "unexpected", "message": str(exc)})
            db.update_file(rec.id, status=FileStatus.failed, error_type="unexpected",
                           error_message=str(exc))
            db.add_error("batch", "unexpected", str(exc), job_id=job_id, file_id=rec.id)
            log.error("failed: %s (%s)", rec.original_name, exc)

    status = JobStatus.completed if failed == 0 else JobStatus.completed_with_errors
    db.update_job(job_id, status=status.value, finished_at=now_iso(),
                  succeeded=succeeded, failed=failed)
    _write_job_artifacts(cfg, db, job_id, records, errors, succeeded, failed)
    db.close()
    return BatchResult(job_id=job_id, total=len(records), succeeded=succeeded,
                       failed=failed, errors=errors)


def transcribe_one(cfg: Config, path: Path, *, allow_cloud: bool = False, language: str | None = None) -> str:
    result = run_batch(cfg, [path], allow_cloud=allow_cloud, language=language)
    return result.job_id


def _prepare_files(cfg: Config, db: Database, job_id: str, files: list[Path]) -> list[FileRecord]:
    records: list[FileRecord] = []
    for path in files:
        rec = FileRecord(
            id=new_id("file"), job_id=job_id, original_name=path.name,
            stored_path="", status=FileStatus.queued,
        )
        try:
            probe = validate(path, cfg)
            stored = store_upload(path, job_id, cfg)
            sha, size = fingerprint(path)
            rec.stored_path = str(stored)
            rec.sha256 = sha
            rec.size_bytes = size
            rec.duration_s = probe.duration_s
            rec.container = probe.container
            rec.audio_codec = probe.audio_codec
        except IngestError as exc:
            rec.status = FileStatus.failed
            rec.error_type = exc.error_type
            rec.error_message = exc.message
            rec.stored_path = str(path)
        db.create_file(rec)
        records.append(rec)
    return records


def _records_from_db(db: Database, job_id: str) -> list[FileRecord]:
    out: list[FileRecord] = []
    for row in db.files_for_job(job_id):
        out.append(
            FileRecord(
                id=row["id"], job_id=row["job_id"], original_name=row["original_name"],
                stored_path=row["stored_path"], sha256=row["sha256"], size_bytes=row["size_bytes"],
                duration_s=row["duration_s"], container=row["container"], audio_codec=row["audio_codec"],
                status=FileStatus(row["status"]), progress=row["progress"] or 0.0,
                language=row["language"], mixed_language=bool(row["mixed_language"]),
            )
        )
    return out


def _write_job_artifacts(cfg, db, job_id, records, errors, succeeded, failed) -> None:
    job_dir = cfg.data_dir / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    with (job_dir / "errors.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "stage", "error_type", "message"])
        writer.writeheader()
        writer.writerows(errors)
    (job_dir / "errors.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8")

    total_min = sum((r.duration_s or 0) for r in records) / 60.0
    lines = [
        f"Job: {job_id}",
        f"Files: {len(records)} | succeeded: {succeeded} | failed: {failed}",
        f"Total audio: {total_min:.1f} min",
        f"Output: {cfg.output_dir / job_id}",
    ]
    (job_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    file_logger(cfg.data_dir / "logs", job_id).info("job finished: %s ok, %s failed", succeeded, failed)
