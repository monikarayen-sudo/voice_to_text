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
| `audio.py` | PyAV decode to 16 kHz mono WAV, gain normalisation for quiet input. |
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

- **Base Whisper (English, extended):** `word_timestamps=True` + VAD regions.
- **Indic fine-tunes (Tamil, Hindi):** `word_timestamps=False`; each unit is a VAD speech region
  and its start/end become the segment times. Forcing timestamp tokens on these models can derail
  decoding, so we never do it.
- **Code-mixed (en–ta, en–hi):** one unit per VAD region, `word_timestamps=False`. Each unit is
  decoded by the fast multilingual model with automatic language detection; if it reports Tamil or
  Hindi the unit is re-decoded with the matching fine-tune. Units therefore carry the right script
  (English words stay Latin) and VAD gives the timing.

## Audio level

`audio.normalize_gain` lifts quiet recordings before VAD. Whisper normalises its input internally,
but Silero VAD works on absolute energy: a −42 dBFS dictaphone recording made VAD report silence and
drop whole sentences. Gain is a single global scalar, so the transcript is unchanged apart from
level. VAD also pads every region by 400 ms — trimming a word costs accuracy, extra silence does
not.

## Language ID cost

LID uses the fast multilingual model (`asr.lid_model: en` = `large-v3-turbo`), tiled windows, not
`large-v3`. Whisper pads every call to a 30 s window, so five LID windows on a 25 s file cost five
full encoder passes; at `large-v3` prices that was ~1.2× realtime before any transcription.

## Error isolation

Every file runs inside its own try/except. Failures are recorded in `errors.csv` / `errors.json`
and the batch continues. A file left mid-flight after a crash is marked `failed` on startup and
can be retried with `vtt batch --resume JOB_ID`.
