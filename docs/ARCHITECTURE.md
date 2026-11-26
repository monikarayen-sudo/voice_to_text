# Architecture

```
CLI (Typer)                          Gradio UI (127.0.0.1)
     \                               /
      \                             /
       Job service / queue  ->  SQLite (WAL), resume
                    |
                    v
        Per-file pipeline
        ingest -> decode -> VAD regions -> LID -> router
              -> per-language ASR -> merge -> confidence
              -> (diarize, optional) -> canonical JSON
              -> TXT + PDF -> storage
```

## Modules (`src/vtt/`)

| Module | Responsibility |
|---|---|
| `config.py` | Typed settings from YAML + env; model resolution. |
| `models.py` | Domain models, canonical transcript schema. |
| `db.py` | SQLite schema + repositories. |
| `ingest.py` | Extension allowlist, PyAV probe, hashing, copy. |
| `audio.py` | PyAV decode to 16 kHz mono WAV. |
| `vad.py` | Silero VAD speech regions (timestamp backbone). |
| `chunking.py` | Regions -> ASR units (word vs VAD-region modes). |
| `lid.py` | Aggregated language detection + mixed detection. |
| `asr/` | Backend protocol, router, faster-whisper engine, Indic/Hinglish wrappers, cloud backstops. |
| `merge.py` | Offset, overlap dedupe, monotonic times. |
| `confidence.py` | Segment/file confidence + flags. |
| `quality.py` | File-level quality notes. |
| `report/` | Canonical builder, TXT renderer, HTML template + Playwright PDF. |
| `pipeline.py` | Per-file orchestration + error taxonomy. |
| `batch.py` | Job queue, per-file isolation, resume, error log. |
| `storage.py` | Paths, safe filenames, atomic writes, deletion. |
| `doctor.py` | Environment diagnostics. |
| `models_setup.py` | Download base models, convert fine-tunes. |
| `eval/` | Manifest, WER/CER metrics, harness. |

## Timestamp strategy

- **Base Whisper (English, extended, mixed-en-hi):** `word_timestamps=True` + VAD regions.
- **Indic fine-tunes (Tamil, Hindi, mixed-en-ta):** `word_timestamps=False`; each unit is a VAD
  speech region and its start/end become the segment times. Forcing timestamp tokens on these
  models can derail decoding, so we never do it.

## Error isolation

Every file runs inside its own try/except. Failures are recorded in `errors.csv` / `errors.json`
and the batch continues. A file left mid-flight after a crash is marked `failed` on startup and
can be retried with `vtt batch --resume JOB_ID`.
