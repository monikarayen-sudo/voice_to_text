"""Spoken digits -> numerals.

Customer-care transcripts are read for IDs: order numbers, phone numbers, pin codes,
ticket numbers. Tamil and Hindi Whisper models write a digit sequence as number words
(`நான்கு ஏழு இரண்டு ஒன்பது...` / `चार सात दो नौ...`), which an agent cannot paste into
the CRM. This converts a run of at least `min_run` consecutive single-digit words into
numerals, and normalises native digits (०-९, ௦-௯) to ASCII.

It deliberately does NOT touch quantities: `ஆயிரத்து நானூற்று தொண்ணூற்று ஒன்பது`
("one thousand four hundred and ninety nine") stays as words, because that is prose, not
an identifier. Only digit-by-digit runs are collapsed.
"""

from __future__ import annotations

import unicodedata

MIN_RUN = 3

# Single-digit words, including the colloquial forms callers actually use.
DIGIT_WORDS: dict[str, dict[str, str]] = {
    "ta": {
        "பூஜ்ஜியம்": "0", "சுழியம்": "0", "பூச்சியம்": "0",
        "ஒன்று": "1", "ஒன்னு": "1", "ஒண்ணு": "1",
        "இரண்டு": "2", "ரெண்டு": "2",
        "மூன்று": "3", "மூணு": "3",
        "நான்கு": "4", "நாலு": "4",
        "ஐந்து": "5", "அஞ்சு": "5", "ஐந்த": "5",
        "ஆறு": "6", "ஆரு": "6",
        "ஏழு": "7", "ஏழ": "7",
        "எட்டு": "8", "எட்ட": "8",
        "ஒன்பது": "9", "ஒம்பது": "9", "ஒன்பத": "9",
    },
    "hi": {
        "शून्य": "0", "जीरो": "0", "ज़ीरो": "0", "सुन्ना": "0",
        "एक": "1",
        "दो": "2",
        "तीन": "3",
        "चार": "4",
        "पांच": "5", "पाँच": "5", "पाच": "5",
        "छह": "6", "छे": "6", "छः": "6",
        "सात": "7",
        "आठ": "8",
        "नौ": "9",
    },
}

# Devanagari and Tamil numerals -> ASCII.
NATIVE_DIGITS = str.maketrans(
    "०१२३४५६७८९௦௧௨௩௪௫௬௭௮௯",
    "01234567890123456789",
)


def _bare(token: str) -> str:
    """Strip punctuation/space from a token so `நான்கு,` still matches."""
    return "".join(ch for ch in token if unicodedata.category(ch)[0] not in ("P", "S", "Z"))


def normalize_spoken_digits(text: str, language: str | None) -> tuple[str, int]:
    """Collapse digit-by-digit runs into numerals.

    Returns the new text and how many runs were converted (0 means unchanged), so the
    report can say what was altered instead of silently rewriting the transcript.
    """
    if not text:
        return text, 0
    text = text.translate(NATIVE_DIGITS)
    mapping = DIGIT_WORDS.get((language or "").lower())
    if not mapping:
        return text, 0

    tokens = text.split()
    out: list[str] = []
    converted = 0
    i = 0
    while i < len(tokens):
        digits: list[str] = []
        j = i
        while j < len(tokens):
            value = mapping.get(_bare(tokens[j]))
            if value is None:
                break
            digits.append(value)
            j += 1
        if len(digits) >= MIN_RUN:
            out.append("".join(digits))
            converted += 1
            i = j
        else:
            out.append(tokens[i])
            i += 1
    if not converted:
        return text, 0
    return " ".join(out), converted
