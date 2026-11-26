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

_First measured numbers (26 Nov 2026). Tamil/Hindi/base pending model conversion._

| language | local model | n | WER | CER | LID | RTF | note |
|---|---|---|---|---|---|---|---|
| en | large-v3-turbo | 1 (spot) | ~0% on a clean TTS clip | - | manual | 0.19 (300 s) | accurate end-to-end run |
| ta | whisper-tamil-medium | | | | | | pending download/convert |
| hi | whisper-hindi-medium | | | | | | pending download/convert |
| es..zh | large-v3 | | | | | | pending download |
| en–ta / en–hi | mixed models | | | | | | best-effort |

### Performance (measured on the demo laptop, CPU int8, 16 threads)

| model | audio | load s | process s | RTF | peak RAM |
|---|---|---|---|---|---|
| large-v3-turbo (en) | 300 s | 4.6 | 55.9 | **0.19** | 1.03 GB |

Target RTF ≤ 0.75 (stretch 0.5): **met** for English. RTF for a 1-hour file is estimated
≈ 0.19 → well under the 45-minute target. Note: RTF on very short files includes model load
time, so short-clip RTF is higher than the steady-state figure above.

### Report rendering

Verified that PDF reports keep **selectable/extractable** Tamil, Devanagari and Arabic text
(checked with PyMuPDF, not just visual rendering). Covered by
`tests/integration/test_report_pdf.py`.


## Caveats

- Tamil/Hindi fine-tunes do not produce reliable word timestamps; segment times come from VAD.
- Judgement/measurement is on read speech (FLEURS) and a small set of consented recordings;
  conversational audio is harder.
- Cloud backstop numbers are labelled as cloud and never mixed into the local table.
