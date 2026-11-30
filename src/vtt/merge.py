"""Merge per-unit ASR output into a single monotonic transcript."""

from __future__ import annotations

import re

from .asr.base import AsrSegment
from .chunking import Unit
from .models import Segment, Word

_SENTENCE_END = re.compile(r"[.!?。！？]$")
_PUNCT = ".,!?;:…\"'()[]{}<>-–—"


def collapse_token_runs(text: str, min_run: int = 3) -> str:
    """Collapse one word repeated back-to-back `min_run` or more times.

    Whisper loops often show up as a single token repeated ("பண்ணி பண்ணி பண்ணி பண்ணி",
    "thank you thank you thank you"), which the periodic rules below cannot see because
    they need a multi-token period. Two repetitions are left alone: "very very good" is
    legitimate speech, three or more is a decode loop.
    """
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        key = words[i].strip(_PUNCT).casefold()
        j = i + 1
        # Never collapse digits: "6 0 0 0 4" is a PIN read digit by digit, not a loop.
        if key and not key.isdigit():
            while j < len(words) and words[j].strip(_PUNCT).casefold() == key:
                j += 1
        if j - i >= min_run:
            out.append(words[i])
        else:
            out.extend(words[i:j])
        i = j
    return " ".join(out)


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
    text = collapse_token_runs(text)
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
    # 2. Near-exact repeat: the segment is (almost) a repetition of one period, possibly
    #    with the last copy truncated mid-sentence (the usual Whisper loop shape).
    #    Compare *disjoint* consecutive blocks — comparing a prefix with a shifted suffix
    #    always overlaps and matched ordinary speech, truncating whole transcripts.
    for period in range(8, min(n // 2 + 4, n - 3) + 1):
        blocks = [tokens[i:i + period] for i in range(0, n, period)]
        if len(blocks) < 2:
            continue
        base = blocks[0]
        others = [b for b in blocks[1:] if len(b) >= 4]
        if not others:
            continue
        if all(_ratio(base[: len(b)], b) >= similarity for b in others):
            return " ".join(base)
    # 3. Loop that restarts with the same opening words and is cut short mid-sentence.
    #    Require the opening to reappear *verbatim* later in the text: a real loop repeats
    #    its start word for word, while two different statements ("the order number is
    #    4729138 ... the order number is 5140859") do not.
    probe_len = max(24, len(text) // 5)
    if len(text) > 2 * probe_len:
        idx = text.find(text[:probe_len], 8)
        if idx > len(text) * 0.25:
            return text[:idx].strip()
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
