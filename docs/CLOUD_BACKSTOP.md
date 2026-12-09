# Cloud backstop — setup and behaviour

**Status (9 Dec 2026):** wired end to end and covered by 16 automated tests. **No live provider
call has been made yet** because the demo machine has no API key. Until that run exists, Tamil's
15% WER target is undemonstrated.

Local ASR is still the main engine. The cloud backstop is opt-in, per job, and replaces the local
transcript only when the provider returns a complete result. It is never automatic.

## 1. Why it exists

The stakeholder decision (26 Nov) was that Tamil's 15% WER target is met by the cloud backstop,
not by lowering the target. The same path serves en–ta, Hindi and en–hi. Local Tamil is 22.6% WER
(12.7% excluding one loop clip); Sarvam Saaras v4 in `codemix` mode is the agreed route to 15%.

## 2. How it behaves

| Rule | Implementation |
|---|---|
| Off by default | `cloud.enabled: false` in `config/default.yaml` |
| Explicit consent per job | CLI `--allow-cloud`, or the UI checkbox |
| Eligibility | Only languages in `asr.cloud_backstop_eligible`; others are refused |
| Key required | `SARVAM_API_KEY` (or `OPENAI_API_KEY` for the fallback) |
| Per speech unit, not per file | Sarvam REST accepts at most 30 s; units are ≤ 28 s (monolingual) or ≤ 10 s (mixed) |
| Real timestamps | Each unit is cut at its VAD start/end; returned times are offset back to the file and forced monotonic |
| All or nothing | If any unit fails, the provider is abandoned wholesale and the local transcript is kept |
| Visible in the report | Provider, model, audio minutes, estimated USD cost, and a quality note |
| Never silent | A skipped or failed backstop is written to the error log and to the report notes |

Sending one unit per request also lets the code-mixed model hear one speaker turn at a time, which
is the audio local Indic fine-tunes handle worst.

## 3. Turn it on

1. Get a key from the Sarvam dashboard (₹100 of free credits on signup).
2. Set the key in the shell that runs `vtt`:

   ```powershell
   $env:SARVAM_API_KEY = "sk_..."
   ```

3. Enable the feature in `config/default.yaml`:

   ```yaml
   cloud:
     enabled: true
   ```

4. Run one file with consent:

   ```powershell
   .\.venv\Scripts\vtt.exe transcribe "eval\audio\ta_01.wav" --allow-cloud
   ```

5. Check the report. The TXT should contain:

   ```
   Cloud backstop: used (opt-in)
   Cost: local compute 0.4 min at $0.00/h; cloud backstop: sarvam:saaras:v4 (0.3 audio min at $0.0056/min) (USD 0.0017)
   ```

   and the JSON `processing` block should have `cloud_backstop_used: true`, `cost_usd` and
   `models_used: ["sarvam:saaras:v4"]`.

`vtt doctor` reports `cloud backstop  disabled by default (opt-in per job)` when off, and warns if
it is enabled without the key.

## 4. Cost

| Provider | Rate | Source |
|---|---|---|
| Sarvam Speech-to-Text (REST) | ₹0.49 / audio minute, billed per second | Sarvam pricing page, Dec 2026 |
| OpenAI fallback (`gpt-transcribe`) | $0.006 / audio minute (conservative) | config default |

At ~₹88/USD, ₹0.49/min ≈ **$0.0056/min**. That is the default in `config/default.yaml`. The cost in
the report is an estimate: `sum(unit_seconds)/60 × price_per_minute`. It does not include retries or
provider-side rounding, and it has not been reconciled against a real invoice.

Local compute cost is `processing_seconds/3600 × cost.local_cpu_hourly_usd`. The shipped rate is
`0.0`, so a local-only report honestly says `$0` rather than inventing a number. Set a real hourly
rate if you want a true total cost of ownership.

## 5. Failure modes

| What happens | Result |
|---|---|
| Cloud disabled or no `--allow-cloud` | Local transcript, no request |
| Language not on the eligible list | Local transcript, log line, no request |
| No API key | Local transcript, report note says the backstop was skipped |
| One unit fails (400/429/5xx after retries) | Whole provider abandoned, local transcript kept |
| Provider returns no text or no usable times | Same as above |
| Unit longer than 29 s | Unit refused rather than sent (should not occur; chunking caps at 28 s) |
| Sarvam unavailable | Falls through to the OpenAI fallback if that key exists |

A transcript with a silent hole is worse than a lower-accuracy transcript, because the reader cannot
tell that a turn is missing. That is why there is no partial blend.

## 6. Privacy

Audio is sent only when all three conditions hold: `cloud.enabled: true`, `--allow-cloud` on the
job, and a provider key. The default configuration sends nothing. The provider's retention policy
applies to any audio you choose to send; the local-first and no-telemetry guarantees still hold for
every job that does not opt in.

## 7. What is tested

`tests/unit/test_cloud.py` (13 tests) covers:

- unit offsets and monotonic times across units;
- cost = audio minutes × rate;
- one failed unit discards the whole provider;
- fall-through to the second provider;
- ineligible, unsupported and unconfigured providers make no request;
- oversized units are refused;
- provider timestamps are clamped to the unit;
- Sarvam language-code mapping (en+ta → ta-IN) and all three response shapes
  (`segments`, `words`, bare `transcript`).

`tests/integration/test_pipeline_stub.py` adds 3 pipeline tests: the cloud result replaces the local
text and the cost/flags reach the report; no request is made without `--allow-cloud`; and the local
transcript survives when cloud is enabled but no key is present.

Run them with:

```powershell
.\.venv\Scripts\python -m pytest tests/unit/test_cloud.py tests/integration/test_pipeline_stub.py -q
```

## 8. The one remaining step

Make one live Tamil call, then record the result in `docs/ACCURACY.md` and re-render the compliance
PDF. Specifically:

```powershell
$env:SARVAM_API_KEY = "sk_..."
.\.venv\Scripts\vtt.exe eval --manifest eval/manifest_callcentre.jsonl --allow-cloud --out results/cc_cloud
```

Then report: cloud WER/CER, entity recall, actual billed minutes, and whether the response schema
matched. If Sarvam's `segments` field is absent for a mode, the adapter falls back to `words`, then
to the bare transcript — but the live run is what confirms it.
