# Privacy

## Defaults

- **Local is the main engine for every language.** No telemetry and no runtime network calls
  except the explicit, opt-in cloud backstop.
- Model downloads happen only during setup, from pinned Hugging Face revisions.
- Uploaded audio is stored under `data/` with UUID names; original names live only in metadata.
- `data/`, `.env`, model caches and `eval/audio/` are gitignored.
- Reports contain personal data by nature: they are marked "Confidential", the UI binds to
  `127.0.0.1` by default, and access control is documented here.

## Cloud backstop (opt-in only)

Local remains the default. The cloud backstop is:

- **off in config** (`cloud.enabled: false`);
- enabled per job only with `--allow-cloud` (CLI) or the UI checkbox;
- allowed **only for the eligibility list** (Tamil, en–ta, Hindi, en–hi, and the 10 most-used
  languages); ineligible languages are refused;
- logged per job (provider, model, minutes, estimated cost) and stated in the report.

Before using any provider, record a written confirmation that it does not train on the audio,
with the terms and date, in this file.

| Provider | Used for | Notes |
|---|---|---|
| Sarvam Saaras v4 (`codemix`) | Tamil / Tanglish | Preferred Indic backstop; ~₹0.49/min. |
| OpenAI `gpt-transcribe` | Generic | ~$0.0045/min; verify timestamps. |

## Retention and deletion

- Default retention: 30 days (`app.retention_days`), with `delete_audio_after_report: true`.
- Delete artifacts: `vtt delete --older-than 30d --yes` (or `--file`/`--job` variants).
- Deletion overwrites then removes files on a best-effort basis. SSD wear-levelling means secure
  erase cannot be guaranteed; note this in any privacy statement.

## Access control

- Gradio binds to `127.0.0.1`; do not expose it publicly.
- Optional UI password via `VTT_UI_PASSWORD`.
- Keep the machine's disk encrypted (BitLocker) for at-rest protection.
