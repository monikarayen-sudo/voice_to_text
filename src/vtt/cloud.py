"""Opt-in cloud backstop, applied per speech unit.

Two rules shape this module:

1. **Local stays the main engine.** The backstop is attempted only after the local
   transcript exists, only for languages on the confirmed eligible list, and only when
   the job explicitly opts in (``--allow-cloud`` + ``cloud.enabled`` + an API key).

2. **Per unit, not per file.** Sarvam's synchronous endpoint accepts at most 30 s of
   audio per request (their Batch API is asynchronous and takes minutes). Our units are
   already <= 28 s (monolingual) or <= 10 s (code-mixed), so sending one unit per request
   keeps every call inside the provider limit, preserves the local VAD timestamps exactly,
   and lets the code-mixed model hear one speaker turn at a time - which is precisely the
   audio local Indic fine-tunes fail on.

The backstop is all-or-nothing per provider: if a unit fails, the provider is abandoned and
the local transcript is kept. A transcript with a silently missing turn is worse than a
lower-accuracy transcript, because nobody can tell that something is gone.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .asr.base import AsrResult
from .chunking import Unit
from .config import Config
from .logging import get_logger
from .models import Segment

SAMPLE_RATE = 16000
# Provider limit for the synchronous endpoint is 30 s; keep a margin so a padded WAV
# cannot tip a request over and return a 400.
MAX_REQUEST_SECONDS = 29.0


class CloudBackendLike(Protocol):
    name: str
    model_name: str
    price_per_minute_usd: float

    def eligible(self, language: str) -> bool: ...
    def supports(self, language: str) -> bool: ...
    def configured(self) -> bool: ...
    def transcribe_bytes(self, data: bytes, filename: str, language: str | None) -> AsrResult: ...


@dataclass
class CloudOutcome:
    used: bool = False
    segments: list[Segment] = field(default_factory=list)
    model: str = ""
    provider: str = ""
    cost_usd: float = 0.0
    minutes: float = 0.0
    price_per_minute_usd: float = 0.0
    units_sent: int = 0
    units_failed: int = 0
    note: str = ""


def wav_bytes(samples: np.ndarray) -> bytes:
    """Encode mono float samples as a 16 kHz 16-bit WAV for the provider."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())
    return buf.getvalue()


def try_backstop(
    cfg: Config,
    waveform: np.ndarray,
    units: list[Unit],
    language: str,
    duration_s: float,
    *,
    backends: list[CloudBackendLike] | None = None,
) -> CloudOutcome:
    """Send each unit to the first provider that can take it. Never raises.

    Returns ``CloudOutcome(used=False, note=...)`` on any failure so the caller can keep
    the local transcript and still record why the backstop was skipped.
    """
    log = get_logger("cloud")
    if not units:
        return CloudOutcome(note="no speech units to send")

    if backends is None:
        from .asr.openai_cloud import OpenAIBackend
        from .asr.sarvam_cloud import SarvamBackend

        backends = [SarvamBackend(cfg), OpenAIBackend(cfg)]

    reasons: list[str] = []
    last: CloudOutcome | None = None
    for backend in backends:
        try:
            if not backend.eligible(language):
                reasons.append(f"{backend.name}: {language} not on the eligible list")
                continue
            if not backend.supports(language):
                reasons.append(f"{backend.name}: {language} unsupported by this provider")
                continue
            if not backend.configured():
                reasons.append(f"{backend.name}: not configured (missing API key)")
                continue
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"{backend.name}: {exc}")
            continue

        outcome = _run_units(cfg, backend, waveform, units, language, duration_s)
        if outcome.used:
            return outcome
        reasons.append(outcome.note)
        last = outcome
        log.warning("cloud backstop via %s did not complete: %s", backend.name, outcome.note)

    if last is not None:
        # Keep the counts so the caller can say how many units were sent before giving up.
        last.note = "; ".join(r for r in reasons if r)
        return last
    return CloudOutcome(note="; ".join(r for r in reasons if r) or "no cloud provider available")


def _run_units(
    cfg: Config,
    backend: CloudBackendLike,
    waveform: np.ndarray,
    units: list[Unit],
    language: str,
    duration_s: float,
) -> CloudOutcome:
    log = get_logger("cloud")
    collected: list[Segment] = []
    failed = 0
    sent = 0
    minutes = 0.0

    for unit in units:
        span = unit.end_s - unit.start_s
        if span <= 0.05:
            continue
        if span > MAX_REQUEST_SECONDS + 0.01:
            # Should not happen (chunking caps at 28 s), but a 400 is worse than a skip.
            log.warning("unit %s is %.1f s, above the provider limit", unit.index, span)
            failed += 1
            continue
        start_i = int(unit.start_s * SAMPLE_RATE)
        end_i = int(unit.end_s * SAMPLE_RATE)
        chunk = waveform[start_i:end_i]
        if chunk.size == 0:
            continue
        sent += 1
        try:
            result = backend.transcribe_bytes(
                wav_bytes(chunk), f"unit_{unit.index:04d}.wav", language
            )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            log.warning("unit %s failed via %s: %s", unit.index, backend.name, exc)
            continue

        minutes += span / 60.0
        collected.extend(_adopt(result, unit, span))

    # A hole in the middle of a call is not something the reader can detect, so a
    # provider that loses units is abandoned wholesale and the local text is kept.
    if failed:
        return CloudOutcome(
            units_sent=sent,
            units_failed=failed,
            note=f"{backend.name}: {failed} of {sent} unit(s) failed",
        )
    if not collected:
        return CloudOutcome(
            units_sent=sent, units_failed=failed, note=f"{backend.name}: returned no text"
        )

    segments = _monotonic(collected, duration_s)
    if not segments:
        return CloudOutcome(
            units_sent=sent, units_failed=failed,
            note=f"{backend.name}: returned no usable timestamps",
        )

    cost = minutes * backend.price_per_minute_usd
    return CloudOutcome(
        used=True,
        segments=segments,
        model=backend.model_name,
        provider=backend.name,
        cost_usd=round(cost, 6),
        minutes=round(minutes, 3),
        price_per_minute_usd=backend.price_per_minute_usd,
        units_sent=sent,
        note=(
            f"Cloud backstop supplied the transcript ({backend.name}, {backend.model_name}); "
            f"{minutes:.1f} audio minutes, estimated cost ${cost:.4f}. "
            "The provider returns no segment confidence, so confidence is shown as n/a."
        ),
    )


def _adopt(result: AsrResult, unit: Unit, span: float) -> list[Segment]:
    """Convert one unit's provider result into absolute-time segments."""
    out: list[Segment] = []
    for seg in result.segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        start = _clamp(seg.start_s, 0.0, span)
        end = _clamp(seg.end_s, start, span)
        if end - start < 0.01:
            end = min(span, start + 0.01)
        out.append(
            Segment(
                idx=0,
                start_s=unit.start_s + start,
                end_s=unit.start_s + end,
                text=text,
                flags=["cloud_transcript", "cloud_unscored"],
            )
        )
    return out


def _monotonic(segments: list[Segment], duration_s: float) -> list[Segment]:
    """Clamp to the file and force non-decreasing times, the same rule merge_units uses."""
    out: list[Segment] = []
    for seg in segments:
        start = _clamp(seg.start_s, 0.0, duration_s)
        end = _clamp(seg.end_s, start, duration_s)
        if out and start < out[-1].end_s:
            start = out[-1].end_s
        if end <= start:
            end = min(duration_s, start + 0.01)
        if end <= start:
            continue
        seg.start_s = round(start, 3)
        seg.end_s = round(end, 3)
        seg.idx = len(out) + 1
        out.append(seg)
    return out


def _clamp(value: float, low: float, high: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return low
    if value != value:  # NaN
        return low
    return max(low, min(high, value))
