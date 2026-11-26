"""Eval metrics: WER/CER with a script-safe normaliser.

Do NOT strip Devanagari matras/nuktas, Tamil combining marks or Arabic diacritics:
the default Whisper normaliser does, which inflates Indic/Arabic error rates.
"""

from __future__ import annotations

import re
import unicodedata

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_LATIN = re.compile(r"[a-z]", flags=re.ASCII)


def normalize(text: str, language: str | None = None) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _PUNCT.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # lowercase Latin words only; leave Indic/Arabic/CJK scripts untouched
    if language in (None, "en", "es", "fr", "de", "pt", "it"):
        text = text.lower()
    else:
        text = " ".join(
            w.lower() if _LATIN.search(w) and not _has_non_latin(w) else w for w in text.split()
        )
    return text


def _has_non_latin(word: str) -> bool:
    return any(ord(c) > 0x024F for c in word)


def word_error_rate(reference: str, hypothesis: str, language: str | None = None) -> float:
    ref = normalize(reference, language)
    hyp = normalize(hypothesis, language)
    if not ref:
        return 0.0 if not hyp else 1.0
    try:
        import jiwer

        return float(jiwer.wer(ref, hyp))
    except Exception:  # noqa: BLE001
        return _levenshtein_ratio(ref.split(), hyp.split())


def char_error_rate(reference: str, hypothesis: str, language: str | None = None) -> float:
    ref = normalize(reference, language)
    hyp = normalize(hypothesis, language)
    if not ref:
        return 0.0 if not hyp else 1.0
    try:
        import jiwer

        return float(jiwer.cer(ref, hyp))
    except Exception:  # noqa: BLE001
        return _levenshtein_ratio(list(ref), list(hyp))


def _levenshtein_ratio(ref: list, hyp: list) -> float:
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m] / n
