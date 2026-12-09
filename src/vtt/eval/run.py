"""Eval harness: run the pipeline over a manifest and report WER/CER/LID/RTF."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from ..asr import AsrEngine
from ..config import Config
from ..db import Database
from ..models import FileRecord, FileStatus, JobRecord
from ..pipeline import PipelineError, transcribe_file
from ..storage import new_id
from .manifest import load_manifest
from .metrics import UNSPACED_LANGS, char_error_rate, entity_recall, word_error_rate

# PRD targets. Extended languages and the mixed cases are reported honestly with no
# promised target (see PLAN.md), so they intentionally have no entry here.
DEFAULT_TARGETS = {"en": 0.10, "hi": 0.15, "ta": 0.15}


def run_eval(
    cfg: Config,
    manifest_path: Path,
    out_dir: Path,
    models: str | None,
    *,
    allow_cloud: bool = False,
) -> str:
    if models:
        _apply_model_overrides(cfg, models)
    items = load_manifest(manifest_path)
    if not items:
        return "manifest is empty"

    out_dir.mkdir(parents=True, exist_ok=True)
    db = Database(cfg.data_dir / "app.sqlite3")
    job_id = new_id("eval")
    db.create_job(JobRecord(id=job_id, source="cli", input_count=len(items)), config_json=cfg.model_dump_json())
    engine = AsrEngine(cfg)

    rows: list[dict] = []
    for item in items:
        rec = FileRecord(id=new_id("file"), job_id=job_id, original_name=item.path.name,
                         stored_path=str(item.path), status=FileStatus.queued)
        db.create_file(rec)
        try:
            transcript = transcribe_file(
                cfg, db, rec, engine=engine, allow_cloud=allow_cloud
            )
            hypothesis = " ".join(s.text for s in transcript.segments).strip()
            reference = item.reference.read_text(encoding="utf-8").strip() if item.reference and item.reference.exists() else ""
            wer = word_error_rate(reference, hypothesis, item.language) if reference else None
            cer = char_error_rate(reference, hypothesis, item.language) if reference else None
            ents = entity_recall(item.entities, hypothesis, item.language)
            rows.append({
                "id": item.id,
                "language": item.language,
                "detected": transcript.language.code,
                "lid_correct": _lid_ok(transcript.language.code, item.language),
                "mixed_detected": int(transcript.language.mixed),
                "detected_langs": "+".join(transcript.language.detected),
                "wer": wer,
                "cer": cer,
                "entity_recall": ents,
                "rtf": transcript.processing.rtf,
                "processing_s": transcript.processing.processing_s,
                "cost_usd": transcript.processing.cost_usd,
                "cloud_backstop": int(transcript.processing.cloud_backstop_used),
                "condition": item.condition,
                "hypothesis": hypothesis,
            })
        except PipelineError as exc:
            rows.append({"id": item.id, "language": item.language, "detected": "error",
                         "lid_correct": 0, "mixed_detected": 0, "detected_langs": "",
                         "wer": None, "cer": None, "entity_recall": None, "rtf": None,
                         "processing_s": None, "cost_usd": None, "cloud_backstop": 0,
                         "condition": item.condition,
                         "hypothesis": f"ERROR: {exc}"})

    _write_outputs(cfg, db, out_dir, job_id, rows)
    db.close()
    return _summary_text(out_dir, rows)


def _apply_model_overrides(cfg: Config, models: str) -> None:
    for part in models.split(","):
        if ":" in part:
            logical, model_id = part.split(":", 1)
            cfg.asr.models[logical.strip()] = model_id.strip()


def _lid_ok(detected: str, expected: str) -> int:
    """Correct if the detected language matches, or is a member of a mixed pair.

    Mixed items are labelled `en+ta` / `en+hi`; either constituent language is a
    valid primary detection (the mixed flag is recorded separately).
    """
    parts = [p for p in expected.replace("+", "_").split("_") if p]
    if len(parts) > 1:
        return int(detected in parts)
    return int(detected == expected)


def _write_outputs(cfg: Config, db: Database, out_dir: Path, job_id: str, rows: list[dict]) -> None:
    per_file = out_dir / "per_file.csv"
    with per_file.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["id"])
        writer.writeheader()
        writer.writerows(rows)

    agg: dict[str, dict] = defaultdict(
        lambda: {"n": 0, "wer": [], "cer": [], "ents": [], "lid": 0, "rtf": [],
                 "cost": 0.0, "cloud": 0}
    )
    for row in rows:
        lang = row["language"]
        agg[lang]["n"] += 1
        agg[lang]["lid"] += row["lid_correct"]
        if row.get("cost_usd"):
            agg[lang]["cost"] += row["cost_usd"]
        agg[lang]["cloud"] += row.get("cloud_backstop", 0)
        if row["wer"] is not None:
            agg[lang]["wer"].append(row["wer"])
        if row["cer"] is not None:
            agg[lang]["cer"].append(row["cer"])
        if row.get("entity_recall") is not None:
            agg[lang]["ents"].append(row["entity_recall"])
        if row["rtf"] is not None:
            agg[lang]["rtf"].append(row["rtf"])

    per_lang = out_dir / "per_language.csv"
    with per_lang.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["language", "n", "wer", "cer", "entity_recall", "lid_accuracy", "rtf",
                         "cost_usd", "cloud_runs", "target_wer", "pass", "primary_metric"])
        for lang, a in sorted(agg.items()):
            wer = sum(a["wer"]) / len(a["wer"]) if a["wer"] else None
            cer = sum(a["cer"]) / len(a["cer"]) if a["cer"] else None
            ents = sum(a["ents"]) / len(a["ents"]) if a["ents"] else None
            rtf = sum(a["rtf"]) / len(a["rtf"]) if a["rtf"] else None
            target = DEFAULT_TARGETS.get(lang)
            ok = bool(wer is not None and target is not None and wer <= target)
            writer.writerow([lang, a["n"], _f(wer), _f(cer), _f(ents), f"{a['lid']}/{a['n']}",
                             _f(rtf), f"{a['cost']:.4f}", a["cloud"],
                             target if target else "",
                             "yes" if ok else ("n/a" if target is None else "no"),
                             "cer" if lang in UNSPACED_LANGS else "wer"])

    _write_confusion(out_dir, rows)


def _write_confusion(out_dir: Path, rows: list[dict]) -> None:
    """LID confusion matrix: expected language (rows) x detected language (columns)."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        counts[row["language"]][row["detected"]] += 1
    columns = sorted({det for per in counts.values() for det in per})
    with (out_dir / "confusion.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["expected"] + columns)
        for expected in sorted(counts):
            writer.writerow([expected] + [counts[expected].get(col, 0) for col in columns])


def _summary_text(out_dir: Path, rows: list[dict]) -> str:
    lines = [f"eval: {len(rows)} items", f"outputs: {out_dir}"]
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_lang[row["language"]].append(row)
    for lang, items in sorted(by_lang.items()):
        avg = _avg(items, "wer")
        cer = _avg(items, "cer")
        lid = sum(i["lid_correct"] for i in items)
        target = DEFAULT_TARGETS.get(lang)
        flag = ""
        if avg is not None and target is not None:
            flag = "PASS" if avg <= target else "ABOVE TARGET"
        elif avg is not None:
            flag = "reported"
        if lang in UNSPACED_LANGS:
            # WER is meaningless for unspaced scripts (one token per string); CER is primary.
            metric = f"CER={_f(cer)} (WER n/a, unspaced script)"
        else:
            metric = f"WER={_f(avg)}"
        ents = _avg(items, "entity_recall")
        extra = f", entities={_f(ents)}" if ents is not None else ""
        lines.append(
            f"  {lang}: n={len(items)}, {metric}{extra}, LID={lid}/{len(items)} {flag}"
        )
    total_cost = sum(r.get("cost_usd") or 0.0 for r in rows)
    cloud_runs = sum(r.get("cloud_backstop") or 0 for r in rows)
    lines.append(f"cost: USD {total_cost:.4f} total; cloud backstop used on {cloud_runs} file(s)")
    return "\n".join(lines)


def _avg(items: list[dict], key: str) -> float | None:
    values = [i[key] for i in items if i[key] is not None]
    return sum(values) / len(values) if values else None


def _f(value) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else ""
