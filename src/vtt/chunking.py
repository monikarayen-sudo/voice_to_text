"""Chunking: turn speech regions into ASR units.

Two timestamp modes:
  * "word"       - base Whisper models (English + extended + mixed). Group regions into
                   chunks <= max_seconds and use word timestamps.
  * "vad_region" - Indic fine-tunes (Tamil/Hindi). One unit per speech region; the region's
                   start/end become the segment times (their timestamp tokens are unreliable).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .vad import SpeechRegion


@dataclass
class Unit:
    index: int
    start_s: float
    end_s: float
    overlap_prev_s: float = 0.0
    regions: list[SpeechRegion] = field(default_factory=list)
    # Language label for code-mixed audio (None = let the model auto-detect).
    language: str | None = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def _split_long_span(
    start: float, end: float, max_seconds: float, overlap: float
) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    cur = start
    while cur < end - 1e-6:
        stop = min(cur + max_seconds, end)
        spans.append((cur, stop))
        if stop >= end - 1e-6:
            break
        cur = max(stop - overlap, cur + 1e-3)
    return spans


def _merge_regions(regions: list[SpeechRegion], gap_s: float, max_total: float) -> list[SpeechRegion]:
    merged: list[SpeechRegion] = []
    for region in regions:
        if merged:
            prev = merged[-1]
            gap = region.start_s - prev.end_s
            combined = region.end_s - prev.start_s
            if gap <= gap_s and combined <= max_total:
                merged[-1] = SpeechRegion(prev.index, prev.start_s, region.end_s)
                continue
        merged.append(SpeechRegion(region.index, region.start_s, region.end_s))
    return merged


def build_units(
    regions: list[SpeechRegion],
    mode: str,
    max_seconds: float = 28.0,
    overlap_seconds: float = 0.5,
    per_region: bool = False,
    merge_seconds: float | None = None,
) -> list[Unit]:
    """Plan ASR units.

    `per_region=True` keeps one unit per VAD region instead of merging neighbours.
    Code-mixed audio needs this: merging an English turn and a Tamil turn into one
    28 s unit forces a single language choice for both, which is exactly how the
    mixed path used to lose half the transcript.

    `merge_seconds` caps how much *merged* speech a unit may contain. In code-mixed audio
    it also caps a single long region: a 51 s region on a real Tanglish call was decoded
    in one pass and the Tamil fine-tune *summarised away* the agent's return
    instructions, while the same audio in 10 s pieces produced all of them.

    Monolingual vad_region audio keeps `max_seconds` for a single region. Capping it at
    10 s instead cost real accuracy: read-speech Hindi went from 11.0% to 22.4% WER
    because ordinary 10-20 s sentences were chopped mid-thought. The mixed path is the
    only place with evidence for the short cap, so it is the only place that takes it.
    """
    if not regions:
        return []

    units: list[Unit] = []
    if per_region:
        # Code-mixed audio keeps one unit per VAD region: merging an English turn and a
        # Tamil turn into one unit forces a single language choice for both.
        split_at = min(max_seconds, merge_seconds) if merge_seconds else max_seconds
        for region in regions:
            for start, end in _split_long_span(
                region.start_s, region.end_s, split_at, overlap_seconds
            ):
                units.append(Unit(index=len(units), start_s=start, end_s=end, regions=[region]))
        return _stamp_overlap(units, overlap_seconds)

    if mode == "vad_region":
        # Whisper pads every unit to a 30 s window, so very short units waste encoder time.
        # Merge nearby turns, but never glue together more than `merge_seconds` of speech;
        # a single region keeps its natural length up to max_seconds.
        merge_total = merge_seconds if merge_seconds else max_seconds - 1.0
        for region in _merge_regions(regions, gap_s=1.5, max_total=merge_total):
            for start, end in _split_long_span(
                region.start_s, region.end_s, max_seconds, overlap_seconds
            ):
                units.append(Unit(index=len(units), start_s=start, end_s=end, regions=[region]))
        return _stamp_overlap(units, overlap_seconds)

    # "word" mode: greedy grouping of consecutive regions up to max_seconds
    current: list[SpeechRegion] = []
    current_start = 0.0

    def flush() -> None:
        nonlocal current
        if not current:
            return
        for start, end in _split_long_span(current_start, current[-1].end_s, max_seconds, overlap_seconds):
            units.append(Unit(index=len(units), start_s=start, end_s=end, regions=list(current)))
        current = []

    for region in regions:
        if not current:
            current = [region]
            current_start = region.start_s
            continue
        if region.end_s - current_start <= max_seconds:
            current.append(region)
        else:
            flush()
            current = [region]
            current_start = region.start_s
    flush()
    return _stamp_overlap(units, overlap_seconds)


def _stamp_overlap(units: list[Unit], overlap: float) -> list[Unit]:
    for i, unit in enumerate(units):
        unit.overlap_prev_s = 0.0 if i == 0 else overlap
    return units
