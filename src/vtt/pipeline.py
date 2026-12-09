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
from .cloud import try_backstop as try_cloud_backstop
from .confidence import annotate_segment, decoder_compression_threshold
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
from .numerals import normalize_spoken_digits
from .quality import build_quality
from .report import build_transcript, write_outputs
from .storage import new_report_id, now_iso, safe_stem
from .vad import speech_ratio, speech_regions

ProgressFn = Callable[[float], None]

# Languages that a mixed call can be split into.
_MIXED_LANGS = {"en", "ta", "hi"}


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
            # File-level LID answers "what language is this call?", which is wrong for a
            # call that alternates: a 30 s window containing both speakers always picks
            # one. Mixedness is decided per speech region instead (English vs Indic is
            # easy on a short region), and the Indic language from the pooled Indic audio.
            mixed = _detect_mixed(engine, waveform, regions, lid, cfg)
            if mixed:
                lid.mixed = True
                lid.detected = mixed
        rt = route(lid.code, lid.mixed, cfg, lid.detected)
        db.update_file(
            rec.id, language=lid.code, language_confidence=lid.confidence,
            mixed_language=lid.mixed, model=rt.model_id, compute_type=cfg.asr.compute_type,
            progress=0.12,
        )

        # --- Stage 4/5: chunk + ASR ---
        # Code-mixed audio is decoded per VAD region so each speaker turn can be
        # detected in its own language; nothing else needs that split.
        # Indic fine-tunes drop content when a unit glues several turns together, so the
        # *merge* cap is short; a single long utterance keeps its natural length.
        merge_cap = None
        if rt.timestamp_mode == "vad_region" or rt.logical in {"en+ta", "en_hi"}:
            merge_cap = min(cfg.chunking.max_seconds, cfg.chunking.indic_max_seconds)
        units = build_units(
            regions, rt.timestamp_mode, cfg.chunking.max_seconds,
            cfg.chunking.overlap_seconds, per_region=rt.logical in {"en+ta", "en_hi"},
            merge_seconds=merge_cap,
        )
        unit_results, model_fallback, models_used = _run_asr(
            cfg, engine, waveform, units, rt, db, rec, cancel, progress, lid.code
        )

        # --- confidence ---
        segments = merge_units(unit_results)
        # Tamil/Hindi models write digit sequences as number words; an agent needs the ID
        # as digits, so collapse spoken digit runs and say so in the report.
        digit_runs = 0
        if cfg.asr.normalize_spoken_digits:
            # Mixed calls can read IDs in the Indic language even when the file's primary
            # language is English, so use the Indic language for the digit vocabulary.
            digit_lang = next((c for c in rt.candidates if c in INDIC_REFINE), lid.code)
            for seg in segments:
                seg.text, n = normalize_spoken_digits(seg.text, digit_lang)
                digit_runs += n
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
        cloud_cost = 0.0
        cloud_basis = ""
        if allow_cloud and cfg.cloud.enabled:
            if not cfg.is_backstop_eligible(lid.code):
                quality_notes_cloud = None
                log.info("cloud backstop skipped: %s is not on the eligible list", lid.code)
            else:
                outcome = try_cloud_backstop(
                    cfg, waveform, units, lid.code, duration_s
                )
                if outcome.used:
                    # The provider result replaces the local text; a partial blend would
                    # put two different decoders in one report without saying so.
                    segments = outcome.segments
                    cloud_used = True
                    digit_runs = 0
                    cloud_cost = outcome.cost_usd
                    cloud_basis = (
                        f"cloud backstop: {outcome.model} "
                        f"({outcome.minutes:.1f} audio min at "
                        f"${outcome.price_per_minute_usd:.4f}/min)"
                    )
                    models_used = [outcome.model]
                    quality_notes_cloud = outcome.note
                    db.add_error(
                        "cloud_backstop", "ok", outcome.note,
                        job_id=rec.job_id, file_id=rec.id,
                    )
                else:
                    quality_notes_cloud = f"Cloud backstop requested but not used: {outcome.note}"
                    log.warning("%s", quality_notes_cloud)
                    db.add_error(
                        "cloud_backstop", "skipped", outcome.note,
                        job_id=rec.job_id, file_id=rec.id,
                    )
        else:
            quality_notes_cloud = (
                "Cloud backstop requested but disabled in config (cloud.enabled: false)."
                if allow_cloud
                else None
            )

        # --- Stage 7/8: quality + report ---
        unsupported = lid.code not in (cfg.languages.priority + cfg.languages.extended)
        quality = build_quality(
            segments, lid, cfg, ratio,
            model_fallback=model_fallback, unsupported=unsupported,
            backstop_eligible=cfg.is_backstop_eligible(lid.code),
            cloud_used=cloud_used,
        )
        if quality_notes_cloud:
            quality.notes.append(quality_notes_cloud)
        if digit_runs:
            quality.notes.append(
                f"{digit_runs} spoken digit sequence(s) converted to numerals for lookup."
            )
        if not cfg.diarization.enabled:
            note = "Speaker labels unavailable (diarization disabled)."
            if note not in quality.notes:
                quality.notes.append(note)

        processing_s = time.perf_counter() - started
        rtf = processing_s / duration_s if duration_s else None
        hourly = (
            cfg.cost.local_gpu_hourly_usd
            if str(cfg.asr.device).startswith("cuda")
            else cfg.cost.local_cpu_hourly_usd
        )
        local_cost = round((processing_s / 3600.0) * hourly, 6)
        cost_parts = [f"local compute {processing_s / 60.0:.1f} min at ${hourly:.2f}/h"]
        if cloud_basis:
            cost_parts.append(cloud_basis)
        processing = ProcessingInfo(
            pipeline_version=PIPELINE_VERSION,
            models_used=models_used,
            timestamp_mode=rt.timestamp_mode,
            compute_type=cfg.asr.compute_type,
            device=cfg.asr.device,
            unit_seconds=merge_cap or cfg.chunking.max_seconds,
            overlap_seconds=cfg.chunking.overlap_seconds,
            processing_s=round(processing_s, 1),
            rtf=round(rtf, 3) if rtf else None,
            cost_usd=round(local_cost + cloud_cost, 6),
            cost_basis="; ".join(cost_parts),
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


def _detect_mixed(engine, waveform, regions, lid, cfg, sr=16000):
    """Return ['en', 'ta'|'hi'] when the call really uses two languages, else None.

    Region-level labels are reliable for English vs Indic even when they are poor at
    Tamil vs Hindi; the Indic language itself is then decided on the pooled Indic audio,
    which is long enough for the classifier to be trustworthy.
    """
    if not regions:
        return None
    total = sum(r.duration_s for r in regions) or 1.0
    en_s = 0.0
    indic_s = 0.0
    indic_chunks = []
    for region in regions:
        chunk = waveform[int(region.start_s * sr): int(region.end_s * sr)]
        if chunk.size == 0:
            continue
        label = _unit_language(engine, chunk, cfg, _MIXED_LANGS)
        if label == "en":
            en_s += region.duration_s
        elif label in INDIC_REFINE:
            indic_s += region.duration_s
            indic_chunks.append(chunk)
    if en_s / total < cfg.lid.mixed_threshold or indic_s / total < cfg.lid.mixed_threshold:
        return None

    indic = _pooled_indic_language(engine, indic_chunks, lid, cfg)
    if indic is None:
        return None
    return ["en", indic]


def _pooled_indic_language(engine, chunks, lid, cfg, sr=16000):
    """Which Indic language the Indic-labelled regions are in (ta or hi).

    `tiny` is fine for "is this English or Indic" but confuses Tamil with Hindi. This is
    one call on the pooled Indic speech, so a strong model is affordable here and is
    decisive (0.96-0.97 on the call-centre set).
    """
    pooled = _concat(chunks, max_s=30.0, sr=sr)
    if pooled is None:
        return None
    for logical in (cfg.asr.lid_strong_model, "base", cfg.asr.lid_model):
        if logical not in cfg.asr.models and logical not in {"base"}:
            continue
        try:
            _code, _prob, probs = engine.detect_language_full(pooled, logical=logical)
        except Exception:  # noqa: BLE001
            continue
        candidates = {k: float(v) for k, v in dict(probs or {}).items() if k in INDIC_REFINE}
        if candidates:
            best = max(candidates, key=candidates.get)
            if candidates[best] >= 0.40:
                return best
    # fall back to the file-level answer if it is already Indic
    return lid.code if lid.code in INDIC_REFINE else None


def _concat(chunks, max_s: float = 30.0, sr: int = 16000):
    import numpy as np

    if not chunks:
        return None
    joined = np.concatenate([c for c in chunks])[: int(max_s * sr)]
    return joined if joined.size else None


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
    crt = decoder_compression_threshold(cfg, crt_lang)
    per_unit = rt.logical in {"en+ta", "en_hi"} and cfg.asr.mixed_strategy not in {
        "indic_model", "base_per_chunk"
    }
    if per_unit:
        # Label each VAD region with its language (cheap LID), then merge neighbouring
        # regions of the same language. Whisper pads every call to a 30 s window, so
        # decoding one 3 s turn at a time wastes ~90% of the encoder work; grouping
        # brings a two-speaker call down to a handful of full-window decodes.
        candidates = set(rt.candidates) | {"en"}
        # A region that is not clearly English in a mixed call is the caller speaking the
        # Indic language: forcing it is what keeps the script right. Left to automatic
        # detection, the fast model sometimes answers "Hindi" for Tamil audio and emits
        # Devanagari.
        indic_default = next((c for c in candidates if c in INDIC_REFINE), None)
        units = _group_mixed_units(engine, waveform, units, cfg, sr, candidates, indic_default)
    for i, unit in enumerate(units):
        if cancel and cancel.is_set():
            raise PipelineError("asr", "cancelled", "cancelled by user")
        chunk = waveform[int(unit.start_s * sr): int(unit.end_s * sr)]
        if chunk.size == 0:
            continue
        word_ts = (not per_unit) and rt.timestamp_mode == "word"
        if per_unit:
            result = _decode_labeled_unit(cfg, engine, chunk, unit.language, crt)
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


def _group_mixed_units(engine, waveform, units, cfg, sr=16000, candidates=None,
                       default_language=None):
    """Label VAD regions by language and merge neighbours that share one.

    The label comes from the cheap LID model (a few milliseconds of compute per region),
    not from a full decode, so a call costs a couple of decodes instead of one per turn.
    Regions with no confident language take `default_language` (the call's Indic language)
    rather than being dumped into the general-purpose model, whose automatic detection
    can pick the wrong Indic language and emit the wrong script.
    """
    candidates = set(candidates or _MIXED_LANGS)
    labels: list[str | None] = []
    for unit in units:
        chunk = waveform[int(unit.start_s * sr): int(unit.end_s * sr)]
        if not chunk.size:
            labels.append(None)
            continue
        label = _unit_language(engine, chunk, cfg, candidates)
        labels.append(label or default_language)

    grouped: list[Unit] = []
    for unit, label in zip(units, labels, strict=True):
        if grouped:
            prev = grouped[-1]
            same = prev.language == label
            fits = unit.end_s - prev.start_s <= min(
                cfg.chunking.max_seconds, cfg.chunking.indic_max_seconds
            )
            if same and fits:
                grouped[-1] = Unit(
                    index=prev.index, start_s=prev.start_s, end_s=unit.end_s,
                    regions=prev.regions + unit.regions, language=prev.language,
                )
                continue
        grouped.append(Unit(
            index=len(grouped), start_s=unit.start_s, end_s=unit.end_s,
            regions=list(unit.regions), language=label,
        ))
    for i, unit in enumerate(grouped):
        unit.index = i
    return grouped


def _unit_language(engine, chunk, cfg, candidates=None) -> str | None:
    """Language of one speech region, or None when it is not confidently in `candidates`.

    Region audio is short, so the winner must clear a floor *and* beat the runner-up by
    2x; otherwise the region is decoded with automatic detection instead of being forced
    into a language (and therefore a script).
    """
    candidates = set(candidates or _MIXED_LANGS)
    try:
        _code, _prob, all_probs = engine.detect_language_full(chunk, logical=cfg.asr.lid_model)
    except Exception:  # noqa: BLE001
        return None
    probs = {k: float(v) for k, v in dict(all_probs or {}).items() if k in candidates}
    if not probs:
        return None
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    best, best_p = ranked[0]
    runner_up_p = ranked[1][1] if len(ranked) > 1 else 0.0
    floor = max(0.25, cfg.lid.min_confidence * 0.4)
    if best_p >= floor and best_p >= 2.0 * runner_up_p:
        return best
    return None


def _decode_labeled_unit(cfg, engine, chunk, language, crt):
    """Decode a grouped unit with the model for its language (auto-detect when unknown).

    Never uses the LID model to transcribe: `tiny` identifies languages, it does not
    produce usable transcripts. Unlabelled audio goes to the general-purpose model.
    """
    if language in cfg.asr.models:
        logical, hint = language, language
    else:
        logical, hint = _fallback_logical(cfg), None
    try:
        return engine.transcribe(
            chunk, logical=logical, language=hint,
            word_timestamps=False, compression_ratio_threshold=crt,
        )
    except AsrError:
        return _fallback_result(cfg, engine, chunk, crt)


def _fallback_logical(cfg) -> str:
    for logical in ("en", "base"):
        if logical in cfg.asr.models:
            return logical
    return "base"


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


def _manual_lid(code: str, cfg: Config):
    from .lid import LidResult

    return LidResult(code=code, name=LANG_NAMES.get(code, code), confidence=1.0, detected=[code])


def _file_date(path: Path) -> str | None:
    try:
        return time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime))
    except OSError:
        return None
