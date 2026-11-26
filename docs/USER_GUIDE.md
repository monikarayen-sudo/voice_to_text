# User guide

## Install

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

This creates `.venv`, installs the package with PDF/UI/dev extras, and installs the Chromium
browser Playwright uses for PDF rendering.

## Check the machine

```powershell
.venv\Scripts\python -m vtt.cli doctor
```

Green `[ok]` for Python, `av`, `faster-whisper`, `ctranslate2`, `jinja2`, `typer`, fonts and
disk. `playwright`/`gradio` are optional but needed for PDF/UI.

## Get the models (one-time)

```powershell
.venv\Scripts\python scripts\fetch_models.py en ta hi base
```

- `en` downloads `large-v3-turbo` (pre-converted CTranslate2).
- `base` downloads `large-v3`.
- `ta` and `hi` download the Whisper fine-tunes and convert them to CTranslate2 int8 under
  `data/models/`. **Conversion requires PyTorch** (`pip install -e ".[convert]"`); the setup
  script installs it. There is no pre-converted CTranslate2 Tamil/Hindi model on the Hub, so the
  one-time conversion is necessary.

## Transcribe

```powershell
# single file
.venv\Scripts\python -m vtt.cli transcribe "C:\audio\call.mp3" --out reports

# many files / a folder
.venv\Scripts\python -m vtt.cli batch "C:\audio" --recursive --out reports

# force a language (skip detection)
.venv\Scripts\python -m vtt.cli transcribe "C:\audio\call.mp3" --language ta

# use the opt-in cloud backstop for an eligible language, when higher accuracy is needed
.venv\Scripts\python -m vtt.cli transcribe "C:\audio\call.mp3" --allow-cloud
```

Reports land in `reports\<job_id>\<file-name>_transcript.pdf` and `.txt`. The job also writes
`data\jobs\<job_id>\errors.csv` (per-file errors) and `summary.txt`.

## Web UI

```powershell
.venv\Scripts\python -m vtt.cli ui
```

Open http://127.0.0.1:7860, drop in files, optionally pick a language and enable the cloud
backstop, then download the reports.

## Reading a report

- **Summary:** file, duration, date, language + confidence, speakers, overall ASR confidence.
- **Transcript:** timestamped text; low-confidence passages are highlighted (PDF) or prefixed
  with `[LOW CONFIDENCE]` (TXT).
- **Quality notes:** what was uncertain and why.
- **Processing details:** model, compute type, timestamp mode, RTF, cost basis.

## Supported formats

`.mp3 .wav .m4a .mp4 .ogg .flac` (video MP4 is accepted; audio is extracted).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `[FAIL] av` | Reinstall: `.venv\Scripts\python -m pip install -e ".[pdf,ui,dev]"`. |
| No PDF, only TXT | `playwright install chromium`; see `docs/PRIVACY.md` for offline notes. |
| Tamil/Hindi text shows boxes | Install Noto Sans Tamil / Devanagari (or ensure Nirmala UI is present). |
| Very slow | The demo machine is CPU-only; use `large-v3-turbo`-class models and smaller variants. |
| `model missing` | Run `scripts\fetch_models.py`. |
