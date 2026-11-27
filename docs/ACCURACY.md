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
| en | large-v3-turbo | 10 | **0.094** | 0.044 | 10/10 | **PASS** (≤ 10%) |
| hi | vasista22/whisper-hindi-medium | 10 | **0.132** | 0.050 | 10/10 | **PASS** (≤ 15%) |
| ta | vasista22/whisper-tamil-medium | 10 | 0.238 | 0.126 | 10/10 | above local 15% target |
| es | large-v3 | 10 | **0.024** | 0.008 | 10/10 | reported |
| fr | large-v3 | 10 | **0.051** | 0.018 | 10/10 | reported |
| de | large-v3 | 10 | **0.017** | 0.007 | 10/10 | reported |
| pt | large-v3 | 10 | **0.074** | 0.039 | 10/10 | reported |
| it | large-v3 | 10 | **0.044** | 0.017 | 10/10 | reported |
| ar | large-v3 | 10 | 0.158 | 0.030 | 10/10 | reported (CER strong, WER hit by diacritics/spacing) |
| zh | large-v3 | 10 | n/a (see below) | **0.036** | 10/10 | reported (CER primary for Mandarin) |
| en+ta | mixed, sentence-level | 5 | 0.544 → see mixed section | 0.528 | 5/5 | reported |
| en+hi | mixed, sentence-level | 5 | 0.554 → see mixed section | 0.490 | 5/5 | reported |

Reproduce: `.venv\Scripts\python -m vtt.cli eval --manifest eval\manifest_all.jsonl --beam 1 --out results\fleurs_all`

### Mandarin: report CER, not WER

Chinese is written without spaces. WER is meaningless here (a whole sentence is one token, so one
wrong character scores WER 1.0), which is why the harness now prints **CER for Mandarin** and
removes whitespace before scoring. FLEURS zh references are space-separated per character, so the
earlier run scored **WER 1.000 / CER 0.478 on perfect transcripts** — a measurement bug, not a
model failure. Corrected: **CER 0.036** (0.027 excluding `zh_09`).

`zh_09` came out in **Traditional characters** (`最終木輪被鐵輪所取代`) while the reference is
Simplified — a known Whisper behaviour, not an acoustic error. It is the single largest CER
contributor; a Traditional→Simplified normalisation pass (opencc) would remove it and is the
obvious next improvement for Mandarin.

### Arabic: CER 0.030 but WER 0.158

The transcript is close to the reference character by character; the WER gap comes from
word-boundary and clitic differences (Arabic prefixes such as و/ب/ال attach to the following word)
plus unvocalised text. Treat CER as the more meaningful Arabic number and WER as a conservative
bound.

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
- **Mandarin scored with CER**, whitespace removed before scoring (WER was 1.000 on perfect text).
- **LID windows tile the file** instead of overlapping heavily. A 26 s clip used to get a single
  26 s window, so the mixed flag never fired and code-switched files were treated as monolingual.
- **Code-mixed audio is chunked per VAD region.** Merging an English turn and a Tamil turn into one
  28 s unit forces a single language choice for both, which silently dropped half the transcript.

### Mixed language (en–ta, en–hi): what the three strategies show

Code-mixed eval set: `eval/manifest_fleurs_mixed.jsonl`, 5 en+ta and 5 en+hi clips, **sentence-level**
switching (whole FLEURS sentences alternating English/Tamil or English/Hindi with short silences).

<!-- MIXED_RESULTS -->

**Why per-unit routing is the default.** Tamil and Hindi fine-tunes are much better than the base
model on Indic speech, but they render English words in Tamil/Devanagari script. The base model
handles English well and Indic speech poorly. Neither single-model choice can win, and decoding per
VAD region can: each turn goes to the model that is good at that language. Ambiguous units fall
back to base Whisper with automatic detection rather than being forced into a script.

**Honest limitation.** Real Tanglish/Hinglish switches *inside* a sentence ("இந்த meeting நாளைக்கு
postpone ஆகுது"). A VAD region then contains both languages, no per-unit routing can separate them,
and local accuracy drops sharply. That is precisely what the Sarvam Saaras v4 `codemix` backstop is
for: en–ta and en–hi are on the backstop-eligible list. Do not quote the local mixed numbers as a
production guarantee.

### Performance (demo laptop, CPU int8, 16 threads)

**Important:** an early synthetic-noise benchmark showed RTF ≈ 0.19, but noise decodes almost
nothing and is not representative. These are **real-speech** measurements (the 10 FLEURS clips per
language concatenated):

| model | audio | beam | process s | RTF | RAM |
|---|---|---|---|---|---|
| large-v3-turbo (en) | 80 s | 1 | 50.8 | **0.64** | 1.02 GB |
| large-v3-turbo (en) | 80 s | 5 | 97.1 | 1.21 | 1.02 GB |
| vasista22/whisper-hindi-medium | 121 s | 1 | 90.7 | **0.75** | 0.96 GB |
| vasista22/whisper-hindi-medium | 121 s | 5 | 164.0 | 1.36 | 0.96 GB |
| vasista22/whisper-tamil-medium | 106 s | 1 | 69.2 | **0.65** | 0.96 GB |
| vasista22/whisper-tamil-medium | 106 s | 5 | 108.8 | 1.03 | 0.96 GB |

At **beam 1 all three languages meet RTF ≤ 0.75**, so `beam_size` now defaults to 1. Accuracy cost
of greedy decoding is small (en 9.7→9.4%, hi 11.5→13.2%, ta 23.7→23.8%).

**Decoder-fallback fix:** Tamil/Hindi text naturally has `compression_ratio` above the 2.4 bar, so
faster-whisper was re-decoding each segment up to 6× at rising temperature. Non-Latin scripts now
use a 3.0 threshold, which cut Tamil compute by ~3× (whole-file RTF 2.91→1.03 at beam 5) and
removed a class of repetition hallucinations.

**Pipeline note:** the concatenated-clip file is a worst case for the pipeline, which issues one
`transcribe()` call per merged VAD unit; Whisper pads every unit to a 30 s window, so many short
units waste encoder time. Units are now merged up to ~28 s (`gap_s=1.5`). End-to-end pipeline RTF
on this worst-case file (beam 1): **ta 0.82**, **hi 1.05** (en 0.62 at beam 5). Continuous real
recordings merge more efficiently than the concatenated test file, so treat these as an upper
bound. If a specific language still needs to be faster, switch it to the small variant
(`whisper-tamil-small` / `whisper-hindi-small`) in `config/default.yaml`.

### Report rendering

Verified that PDF reports keep **selectable/extractable** Tamil, Devanagari and Arabic text
(checked with PyMuPDF, not just visual rendering). Covered by
`tests/integration/test_report_pdf.py`.


## Caveats

- Tamil/Hindi fine-tunes do not produce reliable word timestamps; segment times come from VAD.
- Judgement/measurement is on read speech (FLEURS) and a small set of consented recordings;
  conversational audio is harder.
- Cloud backstop numbers are labelled as cloud and never mixed into the local table.
