"""Confidence scoring and flag assignment.

Flags annotate text; they never delete or rewrite it. Word-level confidence is used
only when the model provides it (base Whisper); Indic fine-tunes are scored at
segment level.
"""

from __future__ import annotations

import math

from .config import Config
from .models import Segment

FLAG_LOW = "low_confidence"
FLAG_HALLUCINATION = "possible_hallucination"
FLAG_SPARSE = "sparse_speech"
FLAG_NOISY = "noisy"
FLAG_UNCERTAIN_LANG = "uncertain_language"
FLAG_MIXED = "mixed_language"
FLAG_MODEL_FALLBACK = "model_fallback"
FLAG_UNSUPPORTED_LANG = "unsupported_language"
FLAG_BACKSTOP = "cloud_backstop_eligible"
FLAG_OVERLAP = "overlap"
FLAG_SPEAKERS_UNAVAILABLE = "speakers_unavailable"

# Latin-script languages use the standard compression-ratio threshold; others use the
# higher, script-aware bar.
_LATIN_LANGS = {"en", "es", "fr", "de", "pt", "it"}


def compression_threshold(cfg: Config, language: str | None) -> float:
    """Bar for the confidence *flag* (cheap, advisory)."""
    if language and language not in _LATIN_LANGS:
        return max(cfg.confidence.high_compression_ratio, cfg.confidence.nonlatin_compression_ratio)
    return cfg.confidence.high_compression_ratio


def decoder_compression_threshold(cfg: Config, language: str | None) -> float:
    """Bar for the decoder's temperature fallback (expensive: each retry re-decodes).

    Deliberately higher than the flag threshold. Tamil call audio sits around 3.1-3.5
    with perfectly good text; at 3.0 every such window was re-decoded at six
    temperatures, turning a 27 s window into 117 s of compute. Gross repetition loops
    still exceed this bar.
    """
    if language and language not in _LATIN_LANGS:
        return max(cfg.asr.compression_ratio_threshold, cfg.asr.nonlatin_compression_ratio)
    return cfg.asr.compression_ratio_threshold


def score_segment(seg: Segment, cfg: Config) -> float:
    """Return a 0-1 confidence for a segment."""
    word_probs = [w.p for w in seg.words if w.p is not None]
    if word_probs:
        return round(sum(word_probs) / len(word_probs), 3)
    if seg.avg_logprob is not None:
        return round(min(1.0, max(0.0, math.exp(seg.avg_logprob))), 3)
    return 0.0


def annotate_segment(seg: Segment, cfg: Config, language: str | None = None) -> None:
    """Compute confidence and append flags to a segment in place."""
    seg.confidence = score_segment(seg, cfg)
    flags: list[str] = []

    if seg.avg_logprob is not None and seg.avg_logprob < cfg.confidence.low_avg_logprob:
        flags.append(FLAG_LOW)
    if seg.no_speech_prob is not None and seg.no_speech_prob > cfg.confidence.high_no_speech_prob:
        flags.append(FLAG_LOW)
    word_probs = [w.p for w in seg.words if w.p is not None]
    if word_probs:
        low = sum(1 for p in word_probs if p < cfg.confidence.low_word_prob)
        if low / len(word_probs) >= cfg.confidence.low_segment_word_ratio and FLAG_LOW not in flags:
            flags.append(FLAG_LOW)
    if seg.compression_ratio is not None and seg.compression_ratio > compression_threshold(cfg, language):
        flags.append(FLAG_HALLUCINATION)

    for f in flags:
        if f not in seg.flags:
            seg.flags.append(f)


def file_confidence(segments: list[Segment]) -> tuple[float | None, str]:
    """Duration-weighted mean of the segment scores that exist.

    A provider that returns no confidence (the cloud backstop) must read as unknown, not as
    zero: showing 0% would look like a failed transcript rather than an unscored one.
    """
    weighted = [
        (s.confidence, max(0.01, s.end_s - s.start_s))
        for s in segments
        if s.confidence is not None
    ]
    if not weighted:
        return None, "unknown"
    total = sum(d for _c, d in weighted)
    score = sum(c * d for c, d in weighted) / total if total else 0.0
    band = "high" if score >= 0.85 else "medium" if score >= 0.70 else "low"
    return round(score, 3), band
