"""Eval metrics: WER/CER with a script-safe normaliser.

Do NOT strip Devanagari matras/nuktas, Tamil combining marks or Arabic diacritics:
the default Whisper normaliser does, which inflates Indic/Arabic error rates.
"""

from __future__ import annotations

import re
import unicodedata

# Keep letters (L), combining marks (M), numbers (N) and spaces. Remove punctuation (P)
# and symbols (S) only. This preserves Devanagari matras/nuktas, Tamil combining marks
# and Arabic diacritics, which a `[^\w\s]` filter would wrongly delete.

# Scripts written without spaces: whitespace is removed before scoring (CER is primary).
UNSPACED_LANGS = {"zh", "ja", "yue"}


def _strip_punct(text: str) -> str:
    out: list[str] = []
    for ch in text:
        category = unicodedata.category(ch)
        if category[0] in ("P", "S"):
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def normalize(text: str, language: str | None = None) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _strip_punct(text)
    text = re.sub(r"\s+", " ", text).strip()
    if language in UNSPACED_LANGS:
        # Chinese/Japanese are written without spaces; some references (FLEURS zh)
        # come space-separated per character, which would make every hypothesis a
        # single "word" and inflate both WER and CER by ~50%.
        text = re.sub(r"\s+", "", text)
    elif language in (None, "en", "es", "fr", "de", "pt", "it"):
        text = text.lower()
    else:
        text = " ".join(w.lower() if _is_latin_word(w) else w for w in text.split())
    return text


def _is_latin_word(word: str) -> bool:
    return any(c.isalpha() for c in word) and all(ord(c) <= 0x024F for c in word)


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


def entity_recall(entities: list[str], hypothesis: str, language: str | None = None) -> float | None:
    """Fraction of caller-critical entities (IDs, numbers, amounts) found verbatim.

    A customer-care transcript is useless if the order ID or the phone number is wrong,
    even at a good WER, so this is scored separately. Digits are compared with the
    spaces/commas a speaker pauses on removed, so "4 7 2 9" matches "4729".
    """
    if not entities:
        return None
    hyp = _compact_digits(normalize(hypothesis, language))
    found = 0
    for entity in entities:
        needle = _compact_digits(normalize(entity, language))
        if needle and needle in hyp:
            found += 1
    return found / len(entities)


def _compact_digits(text: str) -> str:
    return re.sub(r"(?<=\d)[\s\-.,]+(?=\d)", "", text)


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
