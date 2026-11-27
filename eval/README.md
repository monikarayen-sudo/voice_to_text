# Evaluation set

The product is used by a **customer-care team**, so evaluation focuses on calls:

| condition | what it covers |
|---|---|
| `en` | English calls (agent + customer) |
| `ta` | Tamil calls |
| `hi` | Hindi calls |
| `en+ta` | Tanglish: English agent, Tamil customer, mixed inside the turn |
| `en+hi` | Hinglish: English agent, Hindi customer, mixed inside the turn |

Extended languages (es/fr/de/pt/it/ar/zh) are supported by the product but are **not**
part of the current test focus; their test data was removed.

## Sets

| file | contents |
|---|---|
| `manifest_callcentre.jsonl` | **primary set.** 11 call scenarios x 5 conditions = 55 calls, synthesized agent/customer dialogues, degraded to 8 kHz telephony |
| `manifest_fleurs.jsonl` | 30 real human clips (10 each en/ta/hi), read speech — regression check that we are not tuned to synthetic audio |
| `manifest.jsonl` | older hand-made set (kept for reference) |

Audio lives in `eval/audio/` and is **gitignored** (never commit speech). References are in
`eval/references/{id}.txt`.

## Call-centre set

`scripts/make_callcentre_eval.py` generates it. It exists because read speech does not
represent a support call:

- **two speakers** per call (agent + customer) with different voices;
- **telephony channel**: band-limited to 300–3400 Hz and resampled to **8 kHz**, plus a
  low noise floor — this is the condition that exposed the VAD bug (at Silero's default
  threshold, half the speech in a phone call was discarded);
- **entities**: order IDs, phone numbers, pin codes, amounts, dates, ticket numbers,
  spoken digit by digit, as customers actually read them;
- **code-mixing inside a turn**, not just alternating turns (`"நான் ஒரு order போட்டேன்,
  ஆனால் இன்னும் delivery ஆகல"`).

Scenarios: order status, refund, payment failure, plan change, delivery delay, address
change, product defect, cancellation, billing dispute, warranty claim, escalation.

Rebuild:

```powershell
.\.venv\Scripts\python scripts\make_callcentre_eval.py            # all 5 conditions
.\.venv\Scripts\python scripts\make_callcentre_eval.py --scenarios 3
.\.venv\Scripts\python scripts\make_callcentre_eval.py --no-telephony   # wideband control
```

The audio is **synthetic** (Edge TTS, dev-time only, invented text). No customer audio is
used or generated from real calls. TTS is cleaner than a real call even after the telephony
degradation, so treat absolute WER as optimistic and watch *relative* differences and
entity recall.

## Metrics

`vtt eval` writes `per_file.csv`, `per_language.csv` and `confusion.csv`:

- **WER / CER** — word error rate; CER is primary for unspaced scripts.
- **entity_recall** — fraction of caller-critical IDs/numbers found verbatim in the
  transcript. A transcript with one wrong digit in an order ID is useless to an agent even
  at a good WER, so this is tracked separately.
- **LID** — detected language vs expected, plus a confusion matrix.
- **RTF** — processing seconds per audio second.

Run:

```powershell
.\.venv\Scripts\python -m vtt.cli eval --manifest eval\manifest_callcentre.jsonl --beam 1 --out results\cc_main
```

## FLEURS (real-speech regression)

```powershell
.\.venv\Scripts\python scripts\fetch_fleurs.py --configs en_us ta_in hi_in --count 10
```

FLEURS is CC-BY-4.0, eval only, never shipped. It is read news speech, not calls, so it is
used only to confirm that changes which help synthetic calls do not hurt real human audio.
