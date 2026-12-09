# Status — handover for the 1–5 Dec break

**Last updated:** 9 Dec 2026
**Freeze target:** Mon 30 Nov EOD, tag `midpoint-candidate`.

**Product focus:** customer-care calls in **English, Tamil, Hindi, Tanglish (en–ta) and
Hinglish (en–hi)**. Extended languages remain supported by the router but are out of the
current test focus (their test data was removed).

## What works

- Repo skeleton, typed config, SQLite schema, storage/atomic writes.
- Ingest (validate + probe), PyAV decode, gain normalisation, Silero VAD, chunk planner.
- LID + model router (tiny for LID, per-language models for ASR), **cloud backstop wired
  end to end and live-verified** (opt-in, per speech unit, cost logged).
- Merge/dedupe, spoken-digit normalisation, confidence flags, quality notes, canonical JSON.
- TXT + PDF report rendering (Playwright); **PDF keeps extractable Tamil/Devanagari text**.
- Batch runner with error isolation + resume; CLI (`doctor`, `transcribe`, `batch`, `report`,
  `models`, `eval`, `delete`, `ui`); `--beam`, `--language`, `--mixed-strategy`.
- 113 tests green (unit + pipeline integration + PDF extraction); ruff clean.
- **Customer-care evaluation set**: 55 synthetic agent/customer calls, 8 kHz telephony, 11
  support scenarios, 5 language conditions, with order IDs and phone numbers scored by entity
  recall (`scripts/make_callcentre_eval.py`).

## Measured (details in `docs/ACCURACY.md`)

**Customer-care calls** (55 calls, 8 kHz telephony, two speakers, 11 support scenarios):

| condition | WER | CER | entity recall | LID | RTF |
|---|---|---|---|---|---|
| English | 0.186 | 0.095 | 0.833 | 11/11 | 0.76 |
| Tamil | 0.317 | 0.076 | 0.852 | 11/11 | 1.88 |
| Hindi | 0.315 | 0.177 | 0.926 | 11/11 | 1.33 |
| en–ta | 0.380 | 0.270 | 0.759 | 11/11 | 1.79 |
| en–hi | 0.479 | 0.362 | 0.889 | 11/11 | 1.98 |

**Read-speech regression** (30 real FLEURS clips): en 8.0% (pass), hi 11.0% (pass),
ta 22.6% — 12.7% excluding one repetition-loop clip. LID 30/30.

**Tamil cloud backstop** (11 calls, live): raw 30.9% WER / 12.8% CER → 17.6% / 10.9% with spaced
digits joined → 12.9% / 7.0% with numbers collapsed; entity recall 1.000; USD 0.043 billed.

- Entity recall (digit-spoken IDs) is 0.83–0.93; that is the metric that matters for support work.
- Speed: only English meets RTF ≤ 0.75 on calls. Calls are many short turns and Whisper pads every
  decode to 30 s, so batch decoding is the next real optimisation.
- The call set is **synthetic** (TTS + telephony degradation). No customer audio is used.

## What is not done yet

- Diarization (speaker labels) — optional/stretch; not started.
- Cloud backstop is wired, tested and **live-verified on all 11 Tamil calls** (Sarvam Saaras v4).
  Raw WER 30.9% / CER 12.8%; 17.6% / 10.9% after the reference's spaced-digit fix; 12.9% / 7.0% on
  content words; entity recall 1.000; USD 0.043 billed. The literal ≤15% WER is still not met.
- Gradio UI launched but not yet exercised end-to-end.
- Real (non-synthetic) call recordings not yet tested — needs a consented sample.

## Next three tasks

1. Record or obtain 2-3 consented real support calls (en/ta/hi) and re-run the manifest.
2. Batch decoding through faster-whisper's batched pipeline to close the remaining RTF gap on
   many-turn calls.
3. Decide the Tamil metric with the stakeholder: the live cloud content WER is 12.9% and CER 7.0%,
   but raw WER is 17.6% after the digit-spacing fix because references spell numbers out.

## Known issues / notes

- Tamil/Hindi fine-tunes: word timestamps disabled by design; VAD regions supply times.
- PDF requires `playwright install chromium`; complex-script text is extractable (tested).
- Converting fine-tunes requires PyTorch (`pip install -e ".[convert]"`); there is no pre-converted
  CTranslate2 Tamil/Hindi model on the Hub.
- **VAD threshold is 0.2, not Silero's 0.5.** At 0.5, narrowband (8 kHz) telephone audio loses about
  half its speech and whole turns disappear. Wideband benchmarks do not show this.
- **Two separate compression-ratio bars.** Confidence flag: 3.0 for non-Latin. Decoder fallback: 4.0,
  because Tamil call audio sits at ~3.1 with correct text and each retry re-decodes the window.
- **LID uses `tiny`** (~0.01 RTF) and never transcribes; a strong model is used for one pooled call
  to tell Tamil from Hindi, where `tiny` is unreliable on short regions.
- Spoken digit runs are converted to numerals for Tamil/Hindi; the report notes when it happens.
- `en_hi` currently falls back to base `large-v3` for the mixed route; swap to a Hinglish fine-tune
  once its licence is verified.
- Hindi default is `vasista22/whisper-hindi-medium`; `whisper-hindi-small` / `whisper-tamil-small`
  are wired as speed fallbacks.

## How to run after the break

```powershell
.venv\Scripts\python -m vtt.cli doctor
.venv\Scripts\python -m vtt.cli transcribe "path\to\file.mp3" --out reports
```
