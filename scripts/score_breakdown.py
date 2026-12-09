"""Break a saved eval run into three views of the same error.

The reference files spell numbers out in the target script ("ஆயிரத்து இருநூறு")
and space out spoken IDs ("5 0 0 1 2 3 4"). Any ASR writes the same content as
compact numerals ("1200", "5001234"). Raw WER therefore measures formatting as
much as recognition. This tool shows the three views without re-decoding:

  raw        what the harness reports (kept for comparability with old reports)
  digits     the reference's space-separated digit runs joined on both sides
  content    every number replaced by one token, so style cannot dominate

Usage:
    python scripts/score_breakdown.py results/cc_cloud_ta
    python scripts/score_breakdown.py results/cc_release --reference-dir eval/references
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import jiwer

from vtt.eval.metrics import normalize

# Common spelled-out numbers in the Tamil references. Extend as references grow.
NUMBER_WORDS = {
    "ta": [
        "ஆயிரத்து", "ஆயிரம்", "எழுநூற்று", "இருநூறு", "முந்நூறு", "நூறு",
        "நாற்பத்தொன்பது", "எழுபத்து", "எழுபத்தி", "இருபது", "பத்து", "ஒன்பது",
        "எட்டு", "ஏழு", "ஆறு", "ஐந்து", "நான்காம்", "மூன்றாம்", "மூன்று",
        "இரண்டாவது", "இரண்டாம்", "இரண்டு", "ஒரு", "லட்சம்",
    ],
    "hi": [
        "एक", "दो", "तीन", "चार", "पांच", "पाँच", "छह", "सात", "आठ", "नौ", "दस",
        "बीस", "तीस", "चालीस", "पचास", "साठ", "सत्तर", "अस्सी", "नब्बे", "सौ",
        "हजार", "लाख", "करोड़",
    ],
}


def _digit_runs_joined(text: str) -> str:
    tokens = text.split(" ")
    out: list[str] = []
    run: list[str] = []
    for token in tokens:
        if len(token) == 1 and token.isdigit():
            run.append(token)
            continue
        if len(run) >= 2:
            out.append("".join(run))
        else:
            out.extend(run)
        run = []
        out.append(token)
    if len(run) >= 2:
        out.append("".join(run))
    else:
        out.extend(run)
    return " ".join(t for t in out if t)


def _numbers_to_token(text: str, language: str) -> str:
    words = NUMBER_WORDS.get(language, [])
    if words:
        text = re.sub("|".join(map(re.escape, sorted(words, key=len, reverse=True))), "0", text)
    text = re.sub(r"[0-9]+", "0", text)
    # "0 0 0" from a multi-word number or a spaced digit run is one number.
    text = re.sub(r"(?<![^ ])0(?: 0)+(?![^ ])", "0", text)
    return re.sub(r"\s+", " ", text).strip()


def _wer(ref: str, hyp: str) -> float:
    return float(jiwer.wer(ref, hyp)) if ref else (0.0 if not hyp else 1.0)


def _cer(ref: str, hyp: str) -> float:
    return float(jiwer.cer(ref, hyp)) if ref else (0.0 if not hyp else 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, help="directory containing per_file.csv")
    parser.add_argument("--reference-dir", type=Path, default=Path("eval/references"))
    parser.add_argument("--language", default=None, help="only this language (e.g. ta)")
    args = parser.parse_args()

    rows = list(csv.DictReader(open(args.results / "per_file.csv", encoding="utf-8-sig")))
    if args.language:
        rows = [r for r in rows if r["language"] == args.language]
    if not rows:
        raise SystemExit("no rows selected")

    totals = {name: [0.0, 0.0] for name in ("raw", "digits", "content")}
    for row in rows:
        language = row["language"]
        reference = (args.reference_dir / f"{row['id']}.txt").read_text(encoding="utf-8")
        hypothesis = row["hypothesis"]

        base_ref, base_hyp = normalize(reference, language), normalize(hypothesis, language)
        totals["raw"][0] += _wer(base_ref, base_hyp)
        totals["raw"][1] += _cer(base_ref, base_hyp)

        dig_ref, dig_hyp = _digit_runs_joined(base_ref), _digit_runs_joined(base_hyp)
        totals["digits"][0] += _wer(dig_ref, dig_hyp)
        totals["digits"][1] += _cer(dig_ref, dig_hyp)

        con_ref = _numbers_to_token(base_ref, language)
        con_hyp = _numbers_to_token(base_hyp, language)
        totals["content"][0] += _wer(con_ref, con_hyp)
        totals["content"][1] += _cer(con_ref, con_hyp)

    n = len(rows)
    lang = args.language or "all"
    print(f"{args.results}  language={lang}  n={n}")
    for name, (wer, cer) in totals.items():
        print(f"  {name:8s} WER={wer/n:.3f}  CER={cer/n:.3f}")


if __name__ == "__main__":
    main()
