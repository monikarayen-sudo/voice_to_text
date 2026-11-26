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
- **End-to-end English run works** (synthesized speech → accurate transcript → PDF/TXT/JSON).
- **English RTF measured: 0.19** on a 300 s clip (CPU int8, 1.03 GB RAM).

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
- PDF requires `playwright install chromium` (offline environments need the browser pre-baked).
- Hindi default is `vasista22/whisper-hindi-medium`; IndicWhisper-Hindi can be dropped into
  `data/models/` and referenced by path later.

## How to run after the break

```powershell
.venv\Scripts\python -m vtt.cli doctor
.venv\Scripts\python -m vtt.cli transcribe "path\to\file.mp3" --out reports
```
