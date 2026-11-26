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

Measured 27 Nov 2026 on the demo laptop (CPU int8). Eval set: `google/fleurs` validation split,
**10 clips per language**, human reference text, CC-BY-4.0 (eval only, never shipped).

| language | local model | n | WER | CER | LID | verdict |
|---|---|---|---|---|---|---|
| en | large-v3-turbo | 10 | **0.097** | 0.044 | 10/10 | **PASS** (≤ 10%) |
| hi | vasista22/whisper-hindi-medium | 10 | **0.115** | 0.050 | 10/10 | **PASS** (≤ 15%) |
| ta | vasista22/whisper-tamil-medium | 10 | 0.237 | 0.126 | 10/10 | above local 15% target |
| en+ta / en+hi | mixed (base / routing) | - | - | - | - | not yet measured |
| es..zh | large-v3 | - | - | - | - | not yet measured |

Reproduce: `.venv\Scripts\python -m vtt.cli eval --manifest eval\manifest_fleurs.jsonl --out results\fleurs_final`

### Tamil: the number is dominated by one hallucination

Tamil's 23.7% is skewed by a single clip (`ta_07`) where the model **duplicated the sentence**
(WER 1.125 because the hypothesis is ~2× the reference). Excluding that one loop:

> Tamil WER ≈ **13.8%**, CER ≈ 8% — close to the 15% target.

A conservative exact-duplicate collapse and a shorter Indic region cap (15 s) are applied in the
pipeline; a fuzzy variant was tested and reverted because it truncated valid text. Residual
repetition on very long single utterances is a known fine-tune behaviour and is exactly the case
the **cloud backstop** exists for. If a Tamil file needs the 15% guarantee, enable `--allow-cloud`.

### Fixes found by this measurement

- **LID constrained to the supported set** and **unsupported codes routed to the base model**
  (never forced to English). Before: Hindi was sometimes detected as Urdu and then transcribed as
  English (WER 30.4%). After: **11.5%**.
- **Shorter Indic units** and **exact repeat collapse** to reduce Whisper loops.

### Performance (measured on the demo laptop, CPU int8, 16 threads)

| model | audio | load s | process s | RTF | peak RAM |
|---|---|---|---|---|---|
| large-v3-turbo (en) | 300 s | 4.6 | 55.9 | **0.19** | 1.03 GB |
| large-v3 (base / extended) | 300 s | 6.9 | 99.9 | **0.33** | 1.74 GB |

Target RTF ≤ 0.75 (stretch 0.5): **met** for English and the extended-language model. Estimated
1-hour times at these rates: en ≈ 11 min, extended ≈ 20 min — both under the 45-minute target.
Note: RTF on very short files includes model load time, so short-clip RTF is higher than the
steady-state figures above.

### Report rendering

Verified that PDF reports keep **selectable/extractable** Tamil, Devanagari and Arabic text
(checked with PyMuPDF, not just visual rendering). Covered by
`tests/integration/test_report_pdf.py`.


## Caveats

- Tamil/Hindi fine-tunes do not produce reliable word timestamps; segment times come from VAD.
- Judgement/measurement is on read speech (FLEURS) and a small set of consented recordings;
  conversational audio is harder.
- Cloud backstop numbers are labelled as cloud and never mixed into the local table.
