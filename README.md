# Voice-to-Text Agent

Local-first batch transcription: turn recordings into **one PDF + one TXT report per file**,
in the original language, with timestamps and confidence flags.

- **10 languages + mixed:** English, Tamil, Hindi, Spanish, French, German, Portuguese, Italian,
  Arabic, Mandarin, plus English–Tamil and English–Hindi code-switching.
- **Local is the main engine for every language.** Cloud is an **opt-in backstop** for a confirmed
  eligibility list (Tamil, en–ta, Hindi, en–hi, and the 10 most-used languages), used only when
  you ask for it and only for higher accuracy.
- **Privacy:** no telemetry, no runtime network calls, audio stays on the machine unless you
  explicitly enable the cloud backstop for a job.

See `PLAN.md` for the full build plan and `docs/` for detail.

## Quickstart

```powershell
# 1. Create venv, install, set up the PDF renderer
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

# 2. Check the environment
.venv\Scripts\python -m vtt.cli doctor

# 3. Download base models and convert the Tamil/Hindi fine-tunes (one-time, ~GBs)
#    Conversion of fine-tunes needs PyTorch: pip install -e ".[convert]"
.venv\Scripts\python scripts\fetch_models.py en ta hi base

# 4. Transcribe
.venv\Scripts\python -m vtt.cli transcribe "path\to\recording.mp3" --out reports
.venv\Scripts\python -m vtt.cli batch "path\to\folder" --recursive --out reports

# 5. Local web UI
.venv\Scripts\python -m vtt.cli ui
```

Reports are written to `reports/<job_id>/<file-name>_transcript.pdf` and `.txt`.

## Commands

| Command | Purpose |
|---|---|
| `vtt doctor` | Check Python, audio libs, models, fonts, disk. |
| `vtt transcribe FILE...` | Transcribe one or more files. |
| `vtt batch PATH... [--recursive] [--resume JOB]` | Batch with per-file error isolation. |
| `vtt report FILE_ID --formats pdf,txt` | Re-render reports from canonical JSON. |
| `vtt models download [en ta hi base]` | Download/convert local models. |
| `vtt models list` | Show configured models and readiness. |
| `vtt eval --manifest eval/manifest.jsonl` | Accuracy harness (WER/CER/LID/RTF). |
| `vtt delete --older-than 30d --yes` | Retention / deletion. |
| `vtt ui` | Gradio UI on `127.0.0.1:7860`. |

## How it works

```
ingest -> decode (PyAV) -> VAD regions (Silero) -> LID -> model router
       -> per-language ASR (faster-whisper) -> merge/dedupe -> confidence
       -> canonical JSON -> TXT + PDF (Playwright)
```

- **English** uses `large-v3-turbo` (word timestamps).
- **Tamil / Hindi** use Whisper fine-tunes (`vasista22/whisper-*-medium`), converted to
  CTranslate2 int8. Their timestamp tokens are unreliable, so segment times come from the
  **VAD speech regions**.
- **Extended languages** use base `large-v3`.
- **Mixed** en–hi uses the Hinglish fine-tune if available, else the base model; en–ta is
  best-effort and flagged.
- **Low-confidence** segments are highlighted in the PDF and prefixed in the TXT; they are
  never deleted or rewritten.

## Configuration

Edit `config/default.yaml`, or override paths with `VTT_DATA_DIR` / `VTT_OUTPUT_DIR`.
Copy `.env.example` to `.env` for `HF_TOKEN` (gated models) and cloud keys.

## Performance (CPU)

Measured on the demo laptop (Intel Core Ultra 9, 16 threads, CTranslate2 int8, real speech):

| model | beam | RTF | 1-hour estimate |
|---|---|---|---|
| large-v3-turbo (en) | 1 | **0.64** | ~38 min |
| large-v3-turbo (en) | 5 | 1.21 | ~72 min |
| vasista22/whisper-hindi-medium | 1 | **0.75** | ~45 min |
| vasista22/whisper-tamil-medium | 1 | **0.65** | ~39 min |

All three languages meet the ≤ 0.75 target at **beam 1**, which is now the default. Measured on
concatenated FLEURS clips (real speech); see `docs/ACCURACY.md` for method and caveats.

- RTF = processing seconds / audio seconds. Lower is better; target ≤ 0.75 (1 h in ≤ 45 min).
- **`--beam 1`** is the main CPU speed lever (greedy decoding); default is 5. Use `--beam` on
  `transcribe`/`batch`/`eval` to trade speed for accuracy.
- If a language still misses the target, switch it to the small variant
  (`vasista22/whisper-tamil-small`, `vasista22/whisper-hindi-small`) in `config/default.yaml`.
- Non-Latin scripts use a higher decoder compression-ratio threshold, which avoids expensive
  temperature re-decodes.

## Privacy

Local by default. The cloud backstop is disabled in config and requires `--allow-cloud`
(or the UI checkbox) plus an eligible language. Each cloud job records provider/model/minutes
in the report. See `docs/PRIVACY.md`.

## Requirements

- Windows (tested), Python 3.12, ~32 GB RAM recommended.
- No system `ffmpeg` needed (PyAV bundles FFmpeg).
- CPU-only is supported (int8); a GPU is not required.

## Licence

Proprietary. Third-party notices in `THIRD_PARTY_NOTICES.md`.
