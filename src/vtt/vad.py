"""Voice activity detection via Silero VAD (bundled with faster-whisper)."""

from __future__ import annotations

from dataclasses import dataclass

from .logging import get_logger

log = get_logger("vad")


@dataclass
class SpeechRegion:
    index: int
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def speech_regions(waveform, cfg, sample_rate: int = 16000) -> list[SpeechRegion]:
    """Return speech regions as absolute seconds. Falls back to whole-file on failure."""
    total_s = len(waveform) / float(sample_rate)
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        opts = VadOptions(
            min_silence_duration_ms=cfg.chunking.vad.min_silence_ms,
            min_speech_duration_ms=cfg.chunking.vad.min_speech_ms,
            speech_pad_ms=cfg.chunking.vad.speech_pad_ms,
            threshold=cfg.chunking.vad.threshold,
        )
        raw = get_speech_timestamps(waveform, opts)
        regions = [
            SpeechRegion(i, r["start"] / sample_rate, r["end"] / sample_rate)
            for i, r in enumerate(raw)
        ]
        if not regions:
            log.warning("VAD found no speech; treating whole file as one region")
            return [SpeechRegion(0, 0.0, total_s)] if total_s > 0 else []
        return regions
    except Exception as exc:  # noqa: BLE001
        log.warning("VAD unavailable (%s); using whole-file region", exc)
        return [SpeechRegion(0, 0.0, total_s)] if total_s > 0 else []


def speech_ratio(regions: list[SpeechRegion], duration_s: float) -> float:
    if duration_s <= 0:
        return 0.0
    spoken = sum(r.duration_s for r in regions)
    return min(1.0, spoken / duration_s)
