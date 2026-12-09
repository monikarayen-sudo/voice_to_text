"""Quality notes: aggregate file-level flags and human-readable notes."""

from __future__ import annotations

from .confidence import (
    FLAG_BACKSTOP,
    FLAG_HALLUCINATION,
    FLAG_LOW,
    FLAG_MIXED,
    FLAG_MODEL_FALLBACK,
    FLAG_SPARSE,
    FLAG_UNCERTAIN_LANG,
    FLAG_UNSUPPORTED_LANG,
    file_confidence,
)
from .config import Config
from .lid import LidResult
from .models import QualityInfo, Segment


def build_quality(
    segments: list[Segment],
    lid: LidResult,
    cfg: Config,
    speech_ratio: float,
    model_fallback: bool = False,
    unsupported: bool = False,
    backstop_eligible: bool = False,
    cloud_used: bool = False,
) -> QualityInfo:
    score, band = file_confidence(segments)
    flags: list[str] = []
    notes: list[str] = []
    low_segments = [s for s in segments if FLAG_LOW in s.flags]

    if speech_ratio < 0.10:
        flags.append(FLAG_SPARSE)
        notes.append("Very little speech detected in this recording.")
    if lid.mixed:
        flags.append(FLAG_MIXED)
        notes.append(f"Mixed language detected: {' + '.join(lid.detected)}.")
    if lid.low_confidence:
        flags.append(FLAG_UNCERTAIN_LANG)
        notes.append(
            f"Language detection confidence is low ({lid.confidence:.0%}); transcript may be inaccurate."
        )
    if unsupported:
        flags.append(FLAG_UNSUPPORTED_LANG)
        notes.append("Language is outside the supported set; transcribed with the closest local model.")
    if model_fallback:
        flags.append(FLAG_MODEL_FALLBACK)
        notes.append("The routed model was unavailable; the base model was used instead.")
    if backstop_eligible and not cloud_used:
        flags.append(FLAG_BACKSTOP)
        notes.append("This language is eligible for the opt-in cloud backstop for higher accuracy.")

    for seg in low_segments[:20]:
        notes.append(f"{_ts(seg.start_s)}-{_ts(seg.end_s)} low ASR confidence (possible noise).")
    if any(FLAG_HALLUCINATION in s.flags for s in segments):
        notes.append("Possible repetition/hallucination detected in one or more segments.")

    if not segments:
        notes.append("No speech detected; the transcript is empty.")

    return QualityInfo(
        confidence=score,
        band=band,
        low_confidence_segments=len(low_segments),
        speech_ratio=round(speech_ratio, 3),
        flags=flags,
        notes=notes,
    )


def _ts(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"
