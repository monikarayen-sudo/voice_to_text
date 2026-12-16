"""Command-line interface (Typer)."""

from __future__ import annotations

import time
from pathlib import Path

import typer

from . import __version__
from .config import load_config
from .env import load_env
from .logging import get_logger
from .storage import ensure_dirs

load_env()

app = typer.Typer(add_completion=False, help="Local-first voice-to-text agent.")
models_app = typer.Typer(help="Download and convert local ASR models.")
app.add_typer(models_app, name="models")

log = get_logger("cli")


def _load(config: str | None):
    cfg = load_config(config)
    ensure_dirs(cfg)
    return cfg


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(f"vtt {__version__}")


@app.command()
def doctor(config: str | None = typer.Option(None, "--config", help="Path to config YAML.")) -> None:
    """Check the environment (Python, audio, models, fonts, disk)."""
    from . import doctor as doc

    cfg = _load(config)
    checks = doc.collect(cfg)
    typer.echo(doc.render(checks))
    if any(c.status == doc.FAIL for c in checks):
        raise typer.Exit(code=1)


@app.command()
def transcribe(
    paths: list[Path] = typer.Argument(..., help="Audio/video file(s) to transcribe."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Output directory for reports."),
    language: str | None = typer.Option(None, "--language", "-l", help="Override language (en, ta, hi, es, ...)."),
    allow_cloud: bool = typer.Option(False, "--allow-cloud", help="Allow the opt-in cloud backstop (eligible languages only)."),
    beam: int | None = typer.Option(None, "--beam", help="Beam size (1 = fastest; config default is 1)."),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Transcribe one or more files and write one PDF + one TXT report each."""
    from .batch import run_batch

    cfg = _load(config)
    if out:
        cfg.app.output_dir = out
    if beam:
        cfg.asr.beam_size = beam
    for p in paths:
        if not p.exists():
            typer.echo(f"not found: {p}", err=True)
            raise typer.Exit(code=2)
    result = run_batch(cfg, paths, allow_cloud=allow_cloud, language=language)
    _print_summary(cfg, result)


@app.command()
def batch(
    paths: list[Path] = typer.Argument(..., help="Files or directories to process."),
    recursive: bool = typer.Option(False, "--recursive", "-r", help="Recurse into directories."),
    out: Path | None = typer.Option(None, "--out", "-o"),
    language: str | None = typer.Option(None, "--language", "-l"),
    allow_cloud: bool = typer.Option(False, "--allow-cloud"),
    resume: str | None = typer.Option(None, "--resume", help="Resume a job id (retries non-done files)."),
    beam: int | None = typer.Option(None, "--beam", help="Beam size (1 = fastest; config default is 1)."),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Process many files with per-file error isolation."""
    from .batch import run_batch

    cfg = _load(config)
    if out:
        cfg.app.output_dir = out
    if beam:
        cfg.asr.beam_size = beam
    result = run_batch(
        cfg, paths, recursive=recursive, allow_cloud=allow_cloud, language=language, resume_job=resume
    )
    _print_summary(cfg, result)


@app.command()
def report(
    file_id: str = typer.Argument(..., help="File id (from the DB) to re-render."),
    formats: str = typer.Option("pdf,txt", "--formats"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Re-render reports for a file id from the canonical JSON."""
    import json

    from .models import Transcript
    from .report import write_outputs
    from .storage import safe_stem

    cfg = _load(config)
    from .db import Database

    db = Database(cfg.data_dir / "app.sqlite3")
    row = db.get_file(file_id)
    if not row:
        typer.echo(f"file id not found: {file_id}", err=True)
        raise typer.Exit(code=2)
    json_path = cfg.output_dir / row["job_id"] / f"{safe_stem(row['original_name'])}_transcript.json"
    if not json_path.exists():
        typer.echo(f"canonical JSON not found: {json_path}", err=True)
        raise typer.Exit(code=2)
    transcript = Transcript.model_validate(json.loads(json_path.read_text(encoding="utf-8")))
    outputs = write_outputs(cfg, transcript, json_path.parent, safe_stem(row["original_name"]), formats.split(","))
    for fmt, path in outputs.items():
        if isinstance(path, Path):
            typer.echo(f"{fmt}: {path}")


@models_app.command("download")
def models_download(
    logicals: list[str] = typer.Argument(None, help="Logical names: en ta hi base (default: en ta hi base)."),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Download base models and convert fine-tunes to CTranslate2 int8."""
    from .models_setup import prepare

    cfg = _load(config)
    targets = logicals or ["en", "ta", "hi", "base"]
    results = prepare(cfg, targets)
    for logical, path in results.items():
        typer.echo(f"{logical}: {path}")


@models_app.command("list")
def models_list(config: str | None = typer.Option(None, "--config")) -> None:
    """List configured models and whether they are ready."""
    from .models_setup import cached_models

    cfg = _load(config)
    for logical, model_id, available in cached_models(cfg):
        mark = "ready" if available else "missing"
        typer.echo(f"{logical:12} {mark:8} {model_id}")


@app.command()
def eval(
    manifest: Path = typer.Option(..., "--manifest", help="Eval manifest JSONL."),
    out: Path = typer.Option(Path("results"), "--out"),
    models: str | None = typer.Option(None, "--models", help="Optional model overrides, e.g. en:large-v3-turbo,ta:..."),
    mixed_strategy: str | None = typer.Option(
        None, "--mixed-strategy", help="Mixed decoding: base_per_chunk (default) or indic_model."
    ),
    beam: int | None = typer.Option(None, "--beam", help="Beam size (1 = fastest; config default is 1)."),
    allow_cloud: bool = typer.Option(False, "--allow-cloud", help="Allow the opt-in cloud backstop (eligible languages only)."),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Run the accuracy harness (WER/CER/LID/RTF)."""
    from .eval.run import run_eval

    cfg = _load(config)
    if beam:
        cfg.asr.beam_size = beam
    if mixed_strategy:
        cfg.asr.mixed_strategy = mixed_strategy
    summary = run_eval(cfg, manifest, out, models, allow_cloud=allow_cloud)
    typer.echo(summary)


@app.command()
def delete(
    older_than: str | None = typer.Option(None, "--older-than", help="e.g. 30d, 12h."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Delete stored artifacts (uploads, work audio, reports, logs) per retention."""
    cfg = _load(config)
    days = _parse_duration_days(older_than) if older_than else cfg.app.retention_days
    cutoff = time.time() - days * 86400
    targets: list[Path] = []
    for base in (cfg.data_dir, cfg.output_dir):
        if not base.exists():
            continue
        for path in base.rglob("*"):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    targets.append(path)
            except OSError:
                continue
    typer.echo(f"{len(targets)} files older than {days} day(s) would be deleted.")
    if not targets:
        return
    if not yes and not typer.confirm("Proceed?"):
        raise typer.Exit(code=1)
    from .storage import delete_file_record

    delete_file_record(cfg, targets)
    typer.echo("done.")


@app.command()
def ui(config: str | None = typer.Option(None, "--config")) -> None:
    """Launch the local Gradio web UI (127.0.0.1)."""
    cfg = _load(config)
    try:
        from .ui import build_ui
    except ImportError as exc:  # noqa: BLE001
        typer.echo(f"UI requires gradio: pip install .[ui] ({exc})", err=True)
        raise typer.Exit(code=2) from exc
    build_ui(cfg).launch(server_name=cfg.app.bind, server_port=7860)


def _print_summary(cfg, result) -> None:
    typer.echo("")
    typer.echo(f"job {result.job_id}: {result.succeeded} succeeded, {result.failed} failed of {result.total}")
    typer.echo(f"reports: {cfg.output_dir / result.job_id}")
    if result.errors:
        typer.echo(f"errors: {cfg.data_dir / 'jobs' / result.job_id / 'errors.csv'}")
    if result.failed and not result.succeeded:
        raise typer.Exit(code=1)
    if result.failed:
        raise typer.Exit(code=2)


def _parse_duration_days(value: str) -> float:
    value = value.strip().lower()
    try:
        if value.endswith("d"):
            return float(value[:-1])
        if value.endswith("h"):
            return float(value[:-1]) / 24
        if value.endswith("m"):
            return float(value[:-1]) / 1440
        return float(value)
    except ValueError as exc:
        raise typer.BadParameter(f"invalid duration: {value}") from exc


if __name__ == "__main__":  # pragma: no cover
    app()
