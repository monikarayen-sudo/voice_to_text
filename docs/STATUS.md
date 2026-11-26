# Status — handover for the 1–5 Dec break

**Last updated:** 27 Nov 2026
**Freeze target:** Mon 30 Nov EOD, tag `midpoint-candidate`.

## What works

- Repo skeleton, typed config, SQLite schema, storage/atomic writes.
- Ingest (validate + probe), PyAV decode, Silero VAD regions, chunk planner.
- LID + model router, local faster-whisper engine, Indic/Hinglish wrappers, cloud backstop stubs.
- Merge/dedupe, confidence flags, quality notes, canonical JSON.
- TXT + PDF report rendering (Playwright); **PDF keeps extractable Tamil/Devanagari/Arabic text**.
- Batch runner with error isolation + resume; CLI (`doctor`, `transcribe`, `batch`, `report`,
  `models`, `eval`, `delete`, `ui`); `--beam` and `--language` tuning.
- 34 tests green (unit + pipeline integration + PDF extraction); ruff clean.
- **End-to-end runs work** for English, Tamil and Hindi (FLEURS audio → PDF/TXT/JSON).
- **Real FLEURS accuracy (27 Nov):** en **9.4%** WER (pass ≤10%), hi **13.2%** (pass ≤15%),
  ta **23.8%** (≈13.8% excluding one hallucinated clip), LID **30/30**. See `docs/ACCURACY.md`.
- **Real-speech speed (beam 1):** en RTF 0.64, ta 0.65, hi 0.75 (single-call benchmark);
  end-to-end on a worst-case concatenated file ta 0.82 / hi 1.05. Default `beam_size=1`.
- Local models converted to CTranslate2 int8: `vasista22/whisper-tamil-medium`,
  `vasista22/whisper-hindi-medium`; base `large-v3` and `large-v3-turbo` cached.

## What is not done yet

- Diarization (speaker labels) — optional/stretch; not started.
- Extended-language (es/fr/de/pt/it/ar/zh) and mixed (en–ta, en–hi) accuracy not measured yet.
- Cloud backstop not exercised against a live provider (off by default; not required).
- Gradio UI launched but not yet exercised end-to-end.

## Next three tasks

1. Measure extended + mixed languages on FLEURS clips; fill the rest of `docs/ACCURACY.md`.
2. Try Ubuntu/TTS Hindi & Tamil conversational clips to sanity-check beyond read speech.
3. Keep the 30 Nov candidate runnable: `doctor` → `transcribe` → `batch` on sample files.

## Known issues / notes

- Tamil/Hindi fine-tunes: word timestamps disabled by design; VAD regions supply times.
- PDF requires `playwright install chromium`; complex-script text is extractable (tested).
- Converting fine-tunes requires PyTorch (`pip install -e ".[convert]"`); there is no pre-converted
  CTranslate2 Tamil/Hindi model on the Hub.
- Tamil occasionally duplicates a long single utterance (one FLEURS clip). An exact repeat-collapse,
  ~28 s unit cap and the script-aware compression threshold reduce it; residual cases are what the
  cloud backstop is for.
- **Non-Latin scripts use a 3.0 compression-ratio threshold** for both the confidence flag and the
  decoder fallback — the default 2.4 caused up to 6× temperature re-decodes (slow + hallucinations).
- `en_hi` currently falls back to base `large-v3`; swap to a Hinglish fine-tune once its licence
  is verified.
- Hindi default is `vasista22/whisper-hindi-medium`; `whisper-hindi-small` / `whisper-tamil-small`
  are wired as speed fallbacks.

## How to run after the break

```powershell
.venv\Scripts\python -m vtt.cli doctor
.venv\Scripts\python -m vtt.cli transcribe "path\to\file.mp3" --out reports
```
