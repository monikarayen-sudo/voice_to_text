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
| `vtt eval --manifest eval/manifest_callcentre.jsonl` | Accuracy harness (WER/CER/entity recall/LID/RTF). |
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
- **Mixed en–ta / en–hi**: each VAD region is labelled with its language (cheap LID) and decoded by
  that language's model, so English turns stay in Latin script and Tamil/Hindi turns keep their
  script. Neighbouring regions of the same language are merged so a call costs a few decodes, not
  one per turn. Best-effort and flagged; the cloud backstop is the path to guaranteed accuracy.
- **Spoken digit runs** (Tamil/Hindi number words) are collapsed to numerals so an agent can paste
  an order ID or phone number; the report says when this happened.
- **Low-confidence** segments are highlighted in the PDF and prefixed in the TXT; they are
  never deleted or rewritten.

## Configuration

Edit `config/default.yaml`, or override paths with `VTT_DATA_DIR` / `VTT_OUTPUT_DIR`.
Copy `.env.example` to `.env` for `HF_TOKEN` (gated models) and cloud keys; `vtt` loads the
project-root `.env` automatically and a real shell variable wins over the file. The cloud backstop
still needs `cloud.enabled: true` in the config and `--allow-cloud` on the job.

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
- **`--beam 1`** is the main CPU speed lever (greedy decoding); the config default is already 1. Use `--beam` on
  `transcribe`/`batch`/`eval` to trade speed for accuracy.
- If a language still misses the target, switch it to the small variant
  (`vasista22/whisper-tamil-small`, `vasista22/whisper-hindi-small`) in `config/default.yaml`.

Three settings matter as much as the model, and each was found by measuring calls rather than
read speech:

- **Non-Latin decoder threshold is 4.0** (the confidence *flag* stays at 3.0). Tamil call audio
  naturally sits at ~3.1 with correct text; at 3.0 every such window was re-decoded at six
  temperatures — 117 s of compute for a 27 s window. See `confidence.decoder_compression_threshold`.
- **VAD threshold is 0.2, not Silero's 0.5.** On 8 kHz telephone audio the default discarded about
  half the speech and whole turns disappeared.
- **LID runs on `tiny`** (~0.01 RTF) with escalation to turbo when a window is ambiguous. LID with
  a large model cost ~1.1× realtime because Whisper pads every call to a 30 s window.

Expect call audio to be slower than these read-speech numbers: calls are many short turns, and
each decode pays for a full 30 s window.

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
