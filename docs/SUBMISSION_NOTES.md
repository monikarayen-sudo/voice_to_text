# Submission notes — Voice-to-Text Agent

**Repo:** https://github.com/monikarayen-sudo/voice_to_text (public, branch `main`)
**Submitted:** 11 December 2026 · **Last verified:** 16 December 2026
**One line:** a local-first batch transcriber that turns call recordings into one PDF + one TXT per
recording, in the spoken language, with timestamps, confidence flags and digit-perfect IDs.

---

## 1. What the product does (plain language)

You give it recordings (MP3, WAV, M4A, MP4, OGG, FLAC). For each recording it writes:

- one **PDF** and one **TXT**, named `<file-name>_transcript`;
- the transcript in the **language actually spoken**, not translated;
- a **timestamp** on every line;
- **confidence flags** on unclear lines (never silently deleted or rewritten);
- **IDs as digits** — "four seven two nine one three eight" becomes `4729138`, because that is what
  an agent needs to paste into a CRM.

It runs **on the laptop** by default. Cloud is an **opt-in backstop**, never automatic, and only
for a confirmed list of languages. That is the privacy promise: no telemetry, no audio leaves the
machine unless someone explicitly asks for it.

---

## 2. How to run it

```powershell
# one-time setup (venv, package, PDF browser)
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

# check the machine (models, audio libs, fonts, disk)
.venv\Scripts\python -m vtt.cli doctor

# one-time model download (English/Tamil/Hindi/base)
.venv\Scripts\python scripts\fetch_models.py en ta hi base

# transcribe one file, or a whole folder
.venv\Scripts\python -m vtt.cli transcribe "C:\audio\call.mp3" --out reports
.venv\Scripts\python -m vtt.cli batch "C:\audio" --recursive --out reports

# local web UI
.venv\Scripts\python -m vtt.cli ui
```

Reports land in `reports/<job_id>/<file-name>_transcript.pdf` and `.txt`.

Cloud backstop (optional, off by default):

```dotenv
# .env  (gitignored, loaded automatically)
SARVAM_API_KEY=...
```

```powershell
# config/default.yaml: cloud.enabled: true
.venv\Scripts\python -m vtt.cli transcribe "call.wav" --allow-cloud --language ta
```

---

## 3. What was delivered

| Requirement | Status | Evidence |
|---|---|---|
| One PDF + one TXT per recording | done | asserted per file in tests; both formats render Tamil/Devanagari correctly |
| Original language, original script | done | per-language models; Tamil/Hindi written in their own script |
| Timestamps | done | VAD-region times for Indic fine-tunes, word times for base/turbo |
| Confidence score and flags | done | `low_confidence` and `hallucination` flags in PDF, TXT, JSON |
| 10 languages + mixed | supported | en, ta, hi, es, fr, de, pt, it, ar, zh, plus en–ta and en–hi |
| Mixed-language calls | best effort | per-region routing keeps English Latin and Tamil/Hindi in script; flagged |
| Long files split and joined | done | VAD units, absolute timestamps, seam de-duplication |
| Batch isolation and resume | done | one bad file never stops the batch; `--resume` |
| Local-first / no telemetry | done | network calls only for the opt-in cloud backstop |
| Deletion and retention | done | `vtt delete --older-than 30d` |
| Cost reporting | done | per file in PDF/TXT; rolled up per language by `vtt eval` |
| Cloud backstop | done, live | per speech unit, all-or-nothing, provider/model/minutes/cost logged |

**Tests:** 113 automated tests green, `ruff` clean.

---

## 4. Measured results

> Every number below comes from `vtt eval` and is reproducible from `results/`. Vendor claims are
> not used as results.

### 4.1 Customer-care calls (55 synthetic calls, 8 kHz telephony, two speakers)

| condition | n | WER | CER | entity recall | LID | RTF |
|---|---|---|---|---|---|---|
| English | 11 | 0.186 | 0.095 | 0.833 | 11/11 | 0.76 |
| Tamil | 11 | 0.317 | 0.076 | 0.852 | 11/11 | 1.88 |
| Hindi | 11 | 0.315 | 0.177 | 0.926 | 11/11 | 1.33 |
| en–ta (Tanglish) | 11 | 0.380 | 0.270 | 0.759 | 11/11 | 1.79 |
| en–hi (Hinglish) | 11 | 0.479 | 0.362 | 0.889 | 11/11 | 1.98 |

**Entity recall** = fraction of order IDs / phone numbers / pin codes present verbatim. It is the
number that matters operationally: an agent needs `4729138`, not a fluent paragraph.

### 4.2 Real read speech (FLEURS, 30 real human clips)

| language | n | WER | verdict |
|---|---|---|---|
| en | 10 | **0.080** | PASS (≤ 10%) |
| hi | 10 | **0.110** | PASS (≤ 15%) |
| ta | 10 | 0.226 | 0.127 excluding one repetition-loop clip |

### 4.3 Cloud backstop — Tamil, live (11 calls, Sarvam Saaras v4)

| view | WER | CER | what it means |
|---|---|---|---|
| raw harness | 0.309 | 0.128 | literal metric |
| spaced digits joined | **0.176** | **0.109** | reference `5 0 0 1 2 3 4` vs ASR `5001234` removed |
| numbers collapsed | **0.129** | **0.070** | reference `ஆயிரத்து இருநூறு` vs provider `1200` also removed |

Entity recall **1.000**, LID 11/11, **USD 0.043** billed for the whole run (~7.7 audio minutes at
$0.0056/min). Reproduce: `python scripts/score_breakdown.py results/cc_cloud_ta --language ta`.

**Measurement provenance (say this honestly):** the local table in 4.1 was measured on 27 November,
before the 30 Nov loop-collapse/LID fixes and the 7 Dec mixed-region cap. A re-run was started but
did not finish; the numbers are therefore a slightly conservative historical snapshot, not a
post-fix measurement. The cloud numbers in 4.3 are from the live run on 9 December.

---

## 5. PRD compliance score

Reviewed against 21 criteria from `PLAN.md` §2.1–2.2. Full detail in
`docs/PRD_COMPLIANCE.html` and `docs/PRD_COMPLIANCE_2026-12-09.pdf`.

| Status | Count | Criteria |
|---|---|---|
| Fully met | **14** | 1, 3, 4, 6, 7, 8, 9, 12, 14, 15, 17, 18, 20, 21 |
| Partial | **3** | 2 (1-hour file never run), 13 (LID not measured across 10 languages), 19 (speed on calls) |
| Not met | **4** | 5 (speaker labels), 10 (literal Tamil WER), 11 (extended languages untested), 16 (test coverage) |

---

## 6. Demo in 5–7 minutes

1. **Problem (30 s).** Support calls are QA-sampled by hand; most tools are English-only; audio
   cannot be sent out without consent.
2. **Single Tamil call (2 min).** Transcribe, show detected language, timestamps, the order ID as
   digits, the PDF/TXT in Tamil script, and one low-confidence highlight (not hidden).
3. **Mixed call (1 min).** en–ta or en–hi: English turns stay Latin, caller turns keep their script,
   file flagged `mixed_language`.
4. **Batch + resilience (1.5 min).** Queue 4 files including a corrupt one; 3 finish, the error log
   names the bad one; mention `--resume`.
5. **Accuracy + cost (1 min).** Show the tables above. Say plainly where local is weak and that the
   cloud backstop exists for those cases. Local cost = $0.
6. **Privacy (30 s).** Local is the main engine; cloud is opt-in per job; no training on audio;
   `vtt delete` removes audio and reports.
7. **Close (30 s).** Done vs next: batching for throughput, diarization, real recorded calls.

**Backup:** pre-generated reports and a screen recording, in case the demo laptop is slow.

---

## 7. Honest limitations (do not hide these)

- **Tamil ≤ 15% WER is not met on the literal metric.** The live cloud content WER is 12.9% and CER
  7.0%, entity recall 1.000, but raw WER is 17.6% after fixing the reference's spaced digits. The
  gap is number formatting, not missing content. Recorded as **not met**, not redefined.
- **Local call-centre numbers predate the December fixes** (see 4.1 provenance).
- **Call audio is synthetic** (TTS + 8 kHz degradation). Real accents, packet loss and hold music
  are absent, so absolute WER is optimistic. No customer audio is used.
- **No speaker labels** (diarization deferred by agreement).
- **No PII/PCI redaction** — a real exposure under the DPDP Act 2023.
- **Extended languages are supported but not tested** (their data was removed from the test focus).
- **Speed on calls misses RTF ≤ 0.75** for Hindi/Tamil/mixed because calls are many short turns and
  each decode pays for a 30 s window. Read-speech RTF is 0.64–0.75. Batch decoding is the fix.
- **Cloud is not free** and needs a key; it is an accuracy backstop, not the fast path (cloud RTF
  on calls is ~7.3 because each unit is a network round trip).

---

## 8. What is next

1. Re-run the 55-call set on the current code and refresh the published table.
2. Record 2–3 consented real support calls (en/ta/hi) and re-run the manifest.
3. Batch decoding to close the call-audio RTF gap.
4. Agree the Tamil metric with the stakeholder (literal WER vs number-normalised / CER).
5. Diarization, then PII/PCI redaction.

---

## 9. Glossary (plain-language)

- **ASR** — automatic speech recognition: turning audio into text.
- **WER** — word error rate: edits needed to turn the transcript into the reference, divided by
  reference words. Lower is better.
- **CER** — character error rate: same idea counted per character; fairer for Tamil/Hindi.
- **Entity recall** — share of critical IDs/numbers found exactly. 1.000 = all of them.
- **LID** — language identification: which language is being spoken.
- **VAD** — voice activity detection: finding the speech regions, skipping silence.
- **RTF** — real-time factor: processing seconds per audio second. 0.75 means 1 hour in 45 minutes.
- **Beam size** — how many alternative decodings the model considers. 1 = fastest (greedy).
- **Code-mixing / code-switching** — switching language inside a call (Tanglish, Hinglish).
- **Backstop** — a second engine used only when explicitly requested, to raise accuracy.

---

## 10. Submission checklist

- [x] Repo is public: https://github.com/monikarayen-sudo/voice_to_text
- [x] Working tree clean, `main` pushed
- [x] Compliance PDF present: `docs/PRD_COMPLIANCE_2026-12-09.pdf`
- [x] Accuracy detail: `docs/ACCURACY.md`
- [x] Cloud behaviour and setup: `docs/CLOUD_BACKSTOP.md`
- [x] Privacy statement: `docs/PRIVACY.md`
- [x] User guide: `docs/USER_GUIDE.md`
- [x] Demo script: `docs/DEMO_SCRIPT.md`
- [x] 113 tests green, `ruff` clean
- [x] No secrets committed (`.env` is gitignored; `.env.example` is empty)
- [x] Audio, models and raw results are gitignored (not shareable by link)
