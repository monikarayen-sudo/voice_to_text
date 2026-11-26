# Accuracy results

> Living document. Numbers are filled in by `vtt eval` after the harness runs; do not
> publish vendor claims as our results.

## Target

| Language | Metric | Target |
|---|---|---|
| English | WER | ≤ 10% |
| Hindi | WER | ≤ 15% |
| Tamil | WER | ≤ 15% **via the cloud backstop** (local is best-effort, reported) |
| Extended (es, fr, de, pt, it, ar, zh) | WER/CER | measured and reported honestly (no 15% promise) |
| Mixed (en–ta, en–hi) | WER | best-effort, reported separately |

## Method

- Manifest: `eval/manifest.jsonl`; references in `eval/references/`.
- Normaliser: Unicode NFC, punctuation removed, whitespace collapsed, Latin lowercased only.
  Devanagari matras/nuktas, Tamil combining marks and Arabic diacritics are **preserved**.
- WER for spaced scripts; CER as a secondary metric for Tamil/Hindi/Arabic and primary for
  Mandarin.
- Local models per the router in `PLAN.md` §4.3; Tamil's 15% target is met with the Sarvam
  backstop.

## Results

_(to be filled after the first eval run)_

| language | local model | n | WER | CER | LID | RTF | note |
|---|---|---|---|---|---|---|---|
| en | large-v3-turbo | | | | | | |
| ta | whisper-tamil-medium | | | | | | local best-effort; 15% via cloud |
| hi | whisper-hindi-medium | | | | | | |
| es..zh | large-v3 | | | | | | |
| en–ta / en–hi | mixed models | | | | | | best-effort |

## Caveats

- Tamil/Hindi fine-tunes do not produce reliable word timestamps; segment times come from VAD.
- Judgement/measurement is on read speech (FLEURS) and a small set of consented recordings;
  conversational audio is harder.
- Cloud backstop numbers are labelled as cloud and never mixed into the local table.
