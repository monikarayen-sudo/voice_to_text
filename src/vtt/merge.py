"""Merge per-unit ASR output into a single monotonic transcript."""

from __future__ import annotations

import re

from .asr.base import AsrSegment
from .chunking import Unit
from .models import Segment, Word

_SENTENCE_END = re.compile(r"[.!?。！？]$")


def collapse_repeats(text: str, min_tokens: int = 3, similarity: float = 0.85) -> str:
    """Collapse a segment that repeats its own opening span (Whisper loop artefact).

    Keeps only the head. An exact repeat collapses at any length >= `min_tokens`; a
    near-exact repeat (>=85% of tokens equal over the whole span, period at least 8
    tokens) also collapses, because the fine-tunes reproduce a loop with a word or two
    differing (`பைசண்டன்` / `பைசண்டைன்`).

    Matching is done by *period*: the text is periodic with period p when tokens[0:n-p]
    and tokens[p:] agree. Comparing a head against a shifted tail (the naive version) is
    wrong — for a small shift the two overlap almost entirely, which truncated ordinary
    transcripts (Hindi WER went from 11% to 82%).
    """
    tokens = text.split()
    n = len(tokens)
    if n < 2 * min_tokens:
        return text
    # 1. Exact repeat, possibly truncated at the end ("A" then a partial "A"): compare the
    #    head against a shorter tail. Safe because equality is required.
    for size in range(min_tokens, n):
        tail = tokens[size:]
        if len(tail) >= min_tokens and tokens[: len(tail)] == tail:
            return " ".join(tokens[:size])
    # 2. Near-exact repeat: the segment is (almost) exactly a repetition of one period.
    #    Compare *disjoint* blocks — comparing a prefix with a shifted suffix always
    #    overlaps and matched ordinary speech, truncating whole transcripts.
    for period in range(8, n // 2 + 1):
        reps = n // period
        if reps < 2 or n - reps * period > period // 3:
            continue
        blocks = [tokens[i * period:(i + 1) * period] for i in range(reps)]
        if all(_ratio(blocks[0], block) >= similarity for block in blocks[1:]):
            return " ".join(tokens[:period])
    return text


def _ratio(a: list[str], b: list[str]) -> float:
    import difflib

    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def merge_units(unit_results: list[tuple[Unit, list[AsrSegment]]]) -> list[Segment]:
    """Offset, dedupe overlaps, and enforce monotonic times across units.

    Dedupe is applied only when the previous unit actually overlaps the current
    unit's start (i.e. a long region was split), never between distinct speech
    regions where repeated words are legitimate content.
    """
    merged: list[Segment] = []
    prev_unit_end: float | None = None
    prev_tail_text = ""

    for unit, segs in unit_results:
        overlapping = prev_unit_end is not None and prev_unit_end > unit.start_s + 1e-6
        first = True
        for seg in segs:
            text = seg.text.strip()
            if not text:
                continue
            if overlapping and first and prev_tail_text:
                text = dedupe_text(prev_tail_text, text)
            first = False
            text = collapse_repeats(text)
            if not text:
                continue

            start = unit.start_s + seg.start_s
            end = unit.start_s + seg.end_s
            if end < start:
                end = start
            if merged and start < merged[-1].end_s:
                if start < merged[-1].start_s:
                    start = merged[-1].start_s
                if end <= start:
                    end = start + 0.01

            words = [
                Word(w=w.w, start_s=unit.start_s + w.start_s, end_s=unit.start_s + w.end_s, p=w.p)
                for w in seg.words
            ]
            merged.append(
                Segment(
                    idx=len(merged) + 1,
                    start_s=round(start, 3),
                    end_s=round(end, 3),
                    text=text,
                    words=words,
                    avg_logprob=seg.avg_logprob,
                    no_speech_prob=seg.no_speech_prob,
                    compression_ratio=seg.compression_ratio,
                )
            )
        prev_unit_end = unit.end_s
        prev_tail_text = merged[-1].text if merged else ""
    return _join_adjacent(merged)


def dedupe_text(prev_text: str, next_text: str, max_tokens: int = 20) -> str:
    """Drop a duplicated prefix of next_text that repeats the tail of prev_text."""
    prev_tokens = _tokens(prev_text)[-max_tokens:]
    if not prev_tokens:
        return next_text
    next_raw = next_text.split()
    next_tokens = _tokens(next_text)[:max_tokens]

    best = 0
    for size in range(min(len(prev_tokens), len(next_tokens)), 0, -1):
        if prev_tokens[-size:] == next_tokens[:size]:
            best = size
            break
    if best:
        return " ".join(next_raw[best:]).strip()
    return next_text


def _join_adjacent(segments: list[Segment]) -> list[Segment]:
    """Merge segments that are very close and do not end a sentence."""
    out: list[Segment] = []
    for seg in segments:
        if (
            out
            and out[-1].speaker == seg.speaker
            and seg.start_s - out[-1].end_s < 0.4
            and not _SENTENCE_END.search(out[-1].text)
        ):
            out[-1].text = f"{out[-1].text} {seg.text}".strip()
            out[-1].end_s = seg.end_s
            out[-1].words.extend(seg.words)
            continue
        out.append(seg)
    for i, seg in enumerate(out, start=1):
        seg.idx = i
    return out


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _last_token(text: str) -> str | None:
    tokens = _tokens(text)
    return tokens[-1] if tokens else None
