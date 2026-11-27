"""Per-file pipeline: ingest -> decode -> VAD -> LID -> router -> ASR -> merge ->
confidence -> (diarize) -> report. One file is the unit of failure.
"""

from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import PIPELINE_VERSION
from .asr import AsrEngine, AsrError, route
from .asr.base import AsrSegment
from .audio import DecodeError, decode_to_wav, load_waveform, normalize_gain
from .chunking import Unit, build_units
from .confidence import annotate_segment, compression_threshold
from .config import Config
from .db import Database
from .ingest import IngestError, validate
from .lid import INDIC_REFINE, LANG_NAMES
from .lid import detect as detect_language
from .logging import file_logger
from .merge import merge_units
from .models import (
    FileInfo,
    FileRecord,
    FileStatus,
    LanguageInfo,
    ProcessingInfo,
    Transcript,
)
from .quality import build_quality
from .report import build_transcript, write_outputs
from .storage import new_report_id, now_iso, safe_stem
from .vad import speech_ratio, speech_regions

ProgressFn = Callable[[float], None]


@dataclass
class PipelineError(Exception):
    stage: str
    error_type: str
    message: str

    def __str__(self) -> str:  # pragma: no cover
        return f"[{self.stage}/{self.error_type}] {self.message}"


def transcribe_file(
    cfg: Config,
    db: Database,
    rec: FileRecord,
    *,
    language_override: str | None = None,
    allow_cloud: bool = False,
    progress: ProgressFn | None = None,
    cancel: threading.Event | None = None,
    engine: AsrEngine | None = None,
) -> Transcript:
    """Run the full local pipeline for one file and write its report."""
    started = time.perf_counter()
    log = file_logger(cfg.data_dir / "logs", rec.id)
    engine = engine or AsrEngine(cfg)
    src = Path(rec.stored_path)

    try:
        # --- Stage 0/1: validate + decode ---
        db.update_file(rec.id, status=FileStatus.decoding, progress=0.02)
        probe = validate(src, cfg)
        work_dir = cfg.data_dir / "work" / rec.id
        wav = work_dir / "audio.wav"
        decode_to_wav(src, wav)
        waveform = load_waveform(wav)
        duration_s = len(waveform) / 16000.0
        # Quiet recordings: VAD is energy-based and misses speech below ~-40 dBFS,
        # which silently dropped whole sentences. Gain is a global scalar, so the
        # transcript is unchanged apart from level.
        waveform = normalize_gain(waveform)
        db.update_file(
            rec.id, duration_s=duration_s, container=probe.container,
            audio_codec=probe.audio_codec, progress=0.08,
        )

        # --- Stage 2: VAD regions ---
        regions = speech_regions(waveform, cfg)
        ratio = speech_ratio(regions, duration_s)

        # --- Stage 3: LID + routing ---
        if language_override:
            lid = _manual_lid(language_override, cfg)
        else:
            lid = detect_language(waveform, engine, cfg)
        rt = route(lid.code, lid.mixed, cfg, lid.detected)
        db.update_file(
            rec.id, language=lid.code, language_confidence=lid.confidence,
            mixed_language=lid.mixed, model=rt.model_id, compute_type=cfg.asr.compute_type,
            progress=0.12,
        )

        # --- Stage 4/5: chunk + ASR ---
        # Code-mixed audio is decoded per VAD region so each speaker turn can be
        # detected in its own language; nothing else needs that split.
        units = build_units(
            regions, rt.timestamp_mode, cfg.chunking.max_seconds,
            cfg.chunking.overlap_seconds, per_region=rt.logical in {"en+ta", "en_hi"},
        )
        unit_results, model_fallback, models_used = _run_asr(
            cfg, engine, waveform, units, rt, db, rec, cancel, progress, lid.code
        )

        # --- confidence ---
        segments = merge_units(unit_results)
        # Mixed audio contains Indic script, so score compression ratios against that
        # script's threshold even when the primary detected language is English.
        conf_lang = lid.code
        if rt.logical == "en+ta":
            conf_lang = "ta"
        elif rt.logical == "en_hi":
            conf_lang = "hi"
        for seg in segments:
            annotate_segment(seg, cfg, language=conf_lang)

        cloud_used = False
        if (
            allow_cloud
            and cfg.cloud.enabled
            and cfg.is_backstop_eligible(lid.code)
        ):
            cloud_used = _try_cloud_backstop(cfg, rec, lid.code, db, log)
            if cloud_used:
                models_used = [f"cloud:{cfg.cloud.provider}:{cfg.cloud.model}"]

        # --- Stage 7/8: quality + report ---
        unsupported = lid.code not in (cfg.languages.priority + cfg.languages.extended)
        quality = build_quality(
            segments, lid, cfg, ratio,
            model_fallback=model_fallback, unsupported=unsupported,
            backstop_eligible=cfg.is_backstop_eligible(lid.code),
        )
        if not cfg.diarization.enabled:
            note = "Speaker labels unavailable (diarization disabled)."
            if note not in quality.notes:
                quality.notes.append(note)

        processing_s = time.perf_counter() - started
        rtf = processing_s / duration_s if duration_s else None
        processing = ProcessingInfo(
            pipeline_version=PIPELINE_VERSION,
            models_used=models_used,
            timestamp_mode=rt.timestamp_mode,
            compute_type=cfg.asr.compute_type,
            device=cfg.asr.device,
            unit_seconds=cfg.chunking.max_seconds,
            overlap_seconds=cfg.chunking.overlap_seconds,
            processing_s=round(processing_s, 1),
            rtf=round(rtf, 3) if rtf else None,
            cost_usd=0.0,
            cost_basis="local compute only",
            cloud_backstop_used=cloud_used,
        )

        report_id = new_report_id()
        transcript = build_transcript(
            report_id=report_id,
            file=FileInfo(
                name=rec.original_name,
                sha256=rec.sha256,
                size_bytes=rec.size_bytes,
                duration_s=round(duration_s, 2),
                container=probe.container,
                audio_codec=probe.audio_codec,
                recorded_at=_file_date(src),
                recorded_at_source="file_mtime",
                processed_at=now_iso(),
            ),
            language=LanguageInfo(
                code=lid.code, name=lid.name, confidence=lid.confidence,
                mixed=lid.mixed, detected=lid.detected, manual=bool(language_override),
            ),
            segments=segments,
            quality=quality,
            processing=processing,
        )

        db.update_file(rec.id, status=FileStatus.reporting, progress=0.95)
        stem = safe_stem(rec.original_name)
        out_dir = cfg.output_dir / rec.job_id
        outputs = write_outputs(cfg, transcript, out_dir, stem, cfg.report.formats)
        for fmt in ("txt", "pdf", "json"):
            path = outputs.get(fmt)
            if isinstance(path, Path):
                db.add_report(rec.id, report_id, fmt, str(path), path.stat().st_size, PIPELINE_VERSION)
        db.add_segments(rec.id, segments)

        db.update_file(
            rec.id, status=FileStatus.done, progress=1.0,
            processing_s=round(processing_s, 1), rtf=round(rtf, 3) if rtf else None,
        )
        if progress:
            progress(1.0)
        if outputs.get("errors"):
            log.warning("report written with issues: %s", outputs["errors"])
        return transcript

    except IngestError as exc:
        raise PipelineError("ingest", exc.error_type, exc.message) from exc
    except DecodeError as exc:
        raise PipelineError("decode", "decode_error", str(exc)) from exc
    except AsrError as exc:
        raise PipelineError("asr", "asr_error", str(exc)) from exc
    except PipelineError:
        raise
    except Exception as exc:  # noqa: BLE001
        log.error("pipeline failure: %s\n%s", exc, traceback.format_exc())
        raise PipelineError("pipeline", "internal_error", str(exc)) from exc


def _run_asr(cfg, engine, waveform, units, rt, db, rec, cancel, progress, language):
    unit_results: list[tuple[Unit, list[AsrSegment]]] = []
    model_fallback = False
    models_used: list[str] = []
    total = max(1, len(units))
    sr = 16000
    # Script-aware decoder fallback threshold: Indic/Arabic/CJK text has a naturally
    # higher compression ratio, and the default 2.4 makes faster-whisper re-decode many
    # times at rising temperature (slow + hallucination-prone). Mixed audio can contain
    # Indic script even when the primary detected language is English.
    crt_lang = language
    if rt.logical == "en+ta":
        crt_lang = "ta"
    elif rt.logical == "en_hi":
        crt_lang = "hi"
    crt = compression_threshold(cfg, crt_lang)
    per_unit = rt.logical in {"en+ta", "en_hi"} and cfg.asr.mixed_strategy not in {
        "indic_model", "base_per_chunk"
    }
    refine = per_unit and cfg.asr.mixed_strategy != "turbo_per_unit"
    for i, unit in enumerate(units):
        if cancel and cancel.is_set():
            raise PipelineError("asr", "cancelled", "cancelled by user")
        chunk = waveform[int(unit.start_s * sr): int(unit.end_s * sr)]
        if chunk.size == 0:
            continue
        word_ts = (not per_unit) and rt.timestamp_mode == "word"
        if per_unit:
            result = _mixed_unit_transcribe(cfg, engine, chunk, crt, refine)
        else:
            try:
                result = engine.transcribe(
                    chunk, logical=rt.model_key, language=rt.language_hint,
                    word_timestamps=word_ts, compression_ratio_threshold=crt,
                )
            except AsrError:
                # degrade, don't fail: retry with the base model
                result = _fallback_transcribe(cfg, engine, chunk, rt, word_ts, crt)
                model_fallback = True
        if result.model_name not in models_used:
            models_used.append(result.model_name)
        unit_results.append((unit, _retime_region(result.segments, unit, rt)))
        if progress:
            progress(0.12 + 0.80 * (i + 1) / total)
        db.update_file(rec.id, status=FileStatus.transcribing, progress=round(0.12 + 0.80 * (i + 1) / total, 3))
    return unit_results, model_fallback, models_used or [rt.model_id]


def _mixed_unit_transcribe(cfg, engine, chunk, crt, refine=True):
    """Decode one code-mixed VAD unit, choosing the model from the unit itself.

    A separate language-ID pass would cost a whole extra 30 s encoder window per unit,
    so the first pass *is* the language ID: the fast multilingual model decodes the unit
    with automatic language detection and reports the language it picked. If that is
    Tamil or Hindi, the unit is re-decoded with the matching fine-tune, which is much
    better than the base model on Indic speech. English/other units keep the fast decode.
    """
    try:
        first = engine.transcribe(
            chunk, logical=cfg.asr.lid_model, language=None,
            word_timestamps=False, compression_ratio_threshold=crt,
        )
    except AsrError:
        return _fallback_result(cfg, engine, chunk, crt)

    detected = (first.language or "").lower()
    if not refine or detected not in INDIC_REFINE or detected not in cfg.asr.models:
        return first
    try:
        refined = engine.transcribe(
            chunk, logical=detected, language=detected,
            word_timestamps=False, compression_ratio_threshold=crt,
        )
    except AsrError:
        return first
    # Keep the fast decode if the fine-tune produced nothing at all.
    return refined if refined.segments else first


def _fallback_result(cfg, engine, chunk, crt):
    for logical in ("base", "en"):
        try:
            return engine.transcribe(
                chunk, logical=logical, language=None,
                word_timestamps=False, compression_ratio_threshold=crt,
            )
        except AsrError:
            continue
    raise AsrError("all local models failed")


def _retime_region(segments: list[AsrSegment], unit: Unit, rt) -> list[AsrSegment]:
    """For VAD-region models, force the segment span to the unit's speech region."""
    if rt.timestamp_mode != "vad_region":
        return segments
    if not segments:
        return []
    text = " ".join(s.text for s in segments if s.text).strip()
    if not text:
        return []
    merged = AsrSegment(
        start_s=0.0,
        end_s=unit.duration_s,
        text=text,
        avg_logprob=_min_avg_logprob(segments),
        no_speech_prob=max((s.no_speech_prob or 0.0) for s in segments),
        compression_ratio=max((s.compression_ratio or 0.0) for s in segments),
    )
    return [merged]


def _min_avg_logprob(segments: list[AsrSegment]) -> float | None:
    vals = [s.avg_logprob for s in segments if s.avg_logprob is not None]
    return min(vals) if vals else None


def _fallback_transcribe(cfg, engine, chunk, rt, word_ts, crt=None):
    from .asr import AsrError

    for logical in ("base", "en"):
        try:
            return engine.transcribe(
                chunk, logical=logical,
                language="en" if logical == "en" else None,
                word_timestamps=word_ts, compression_ratio_threshold=crt,
            )
        except AsrError:
            continue
    raise AsrError("all local models failed")


def _try_cloud_backstop(cfg, rec, language, db, log) -> bool:
    """Attempt the cloud backstop. Never raises; records errors and returns success."""
    from .asr.openai_cloud import OpenAIBackend
    from .asr.sarvam_cloud import SarvamBackend

    for backend in (SarvamBackend(cfg), OpenAIBackend(cfg)):
        try:
            backend.transcribe_file(Path(rec.stored_path), language)
            db.add_error("cloud_backstop", "ok", f"cloud backstop used via {backend.name}",
                         job_id=rec.job_id, file_id=rec.id)
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("cloud backstop via %s failed: %s", backend.name, exc)
    return False


def _manual_lid(code: str, cfg: Config):
    from .lid import LidResult

    return LidResult(code=code, name=LANG_NAMES.get(code, code), confidence=1.0, detected=[code])


def _file_date(path: Path) -> str | None:
    try:
        return time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime))
    except OSError:
        return None
