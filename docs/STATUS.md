# Status — handover for the 1–5 Dec break

**Last updated:** 26 Nov 2026
**Freeze target:** Mon 30 Nov EOD, tag `midpoint-candidate`.

## What works

- Repo skeleton, typed config, SQLite schema, storage/atomic writes.
- Ingest (validate + probe), PyAV decode, Silero VAD regions, chunk planner.
- LID + model router, local faster-whisper engine, Indic/Hinglish wrappers, cloud backstop stubs.
- Merge/dedupe, confidence flags, quality notes, canonical JSON.
- TXT + PDF report rendering (Playwright); **PDF keeps extractable Tamil/Devanagari/Arabic text**.
- Batch runner with error isolation + resume; CLI (`doctor`, `transcribe`, `batch`, `report`,
  `models`, `eval`, `delete`, `ui`).
- 31 tests green (unit + pipeline integration + PDF extraction); ruff clean.
- **End-to-end runs work** for English and Tamil (synthesized + FLEURS audio → PDF/TXT/JSON).
- **English RTF measured: 0.19** on a 300 s clip (CPU int8, 1.03 GB RAM).
- **Real FLEURS accuracy (27 Nov):** en **9.7%** WER (pass ≤10%), hi **11.5%** (pass ≤15%),
  ta **23.7%** (≈13.8% excluding one hallucinated clip), LID **30/30**. See `docs/ACCURACY.md`.
- Local models converted to CTranslate2 int8: `vasista22/whisper-tamil-medium`,
  `vasista22/whisper-hindi-medium`; base `large-v3` and `large-v3-turbo` cached.

## What is not done yet

- Model download/convert verified end-to-end on this machine (largest remaining risk).
- First real accuracy numbers (harness exists; run with real audio + references).
- Diarization (speaker labels) — optional/stretch; not started.
- Extended-language + mixed eval recordings and references.
- Cloud backstop tested against a live provider (off by default; not required).

## Next three tasks

1. Run `scripts/fetch_models.py en ta hi base` and record load time / RTF / RAM per model.
2. Generate or collect ≥3 priority-language clips + references; run `vtt eval`.
3. Fix anything the first eval surfaces; keep the 30 Nov candidate runnable.

## Known issues / notes

- Tamil/Hindi fine-tunes: word timestamps disabled by design; VAD regions supply times.
- PDF requires `playwright install chromium`; complex-script text is extractable (tested).
- Converting fine-tunes requires PyTorch (`pip install -e ".[convert]"`); there is no pre-converted
  CTranslate2 Tamil/Hindi model on the Hub.
- Tamil occasionally duplicates a long single utterance (one FLEURS clip). An exact repeat-collapse
  and a 15 s Indic region cap reduce it; residual cases are what the cloud backstop is for.
- Non-Latin scripts use a higher compression-ratio threshold to avoid false hallucination flags.
- `en_hi` currently falls back to base `large-v3`; swap to a Hinglish fine-tune once its licence
  is verified.
- Hindi default is `vasista22/whisper-hindi-medium`; IndicWhisper-Hindi can be dropped into
  `data/models/` and referenced by path later.

## How to run after the break

```powershell
.venv\Scripts\python -m vtt.cli doctor
.venv\Scripts\python -m vtt.cli transcribe "path\to\file.mp3" --out reports
```
