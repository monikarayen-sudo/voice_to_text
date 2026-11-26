# Voice-to-Text Agent — Detailed Build Plan

**Based on:** `Voice_to_Text_Agent_PRD - September.pdf` (PRD v2.1)
**Prepared:** Thursday 26 November 2026
**Revision:** 4 — 26 Nov 2026 (Tamil accuracy via cloud backstop; cloud backstop-eligible list confirmed)
**Project window:** Wed 25 Nov – Fri 11 Dec 2026 (17 calendar days; **11 working days**)
**Mid-point review:** Mon 7 Dec 2026
**Final submission:** Fri 11 Dec 2026
**Status:** Scope and cloud-backstop policy confirmed; implementation not started

**Revision 4 change log**

| Change | Reason |
|---|---|
| **Tamil higher accuracy is delivered by the cloud backstop**, not by lowering the target | Stakeholder: for Tamil, use the cloud fallback for higher accuracy. Local stays best-effort and is flagged; the backstop is the path to the PRD's 15% WER. |
| **Cloud backstop-eligible list confirmed:** Tamil, en–ta, Hindi, en–hi, plus the **10 most-used world languages** | Stakeholder confirmation, 26 Nov. |

**Revision 3 change log (supersedes the language and cloud rows of revision 2)**

| Change | Reason |
|---|---|
| **10-language measure kept:** the product covers **10 languages** — English, Tamil, Hindi **plus** Spanish, French, German, Portuguese, Italian, Arabic, Mandarin — with **mixed en–ta and en–hi** counted alongside | Stakeholder: include en, ta, hi and mixed **as part of the 10 languages**, rather than revising the PRD measure down. |
| En/ta/hi remain the **priority languages** with dedicated fine-tuned models and accuracy targets; the other seven use the **base local Whisper** model | Keeps quality effort where it matters while still meeting the PRD breadth measure. |
| **Local engine is the main engine for every language.** Cloud is a **backup only for languages whose measured accuracy is weak** | Stakeholder: "local option as the main engine, with a cloud service as a backup for languages where accuracy is weak." |

**Revision 2 change log**

| Change | Reason |
|---|---|
| Product languages set to **English, Tamil, Hindi + mixed en–ta / en–hi** | Stakeholder decision, 26 Nov. |
| ASR changed from one global model to a **per-language model router** | Base Whisper is weak on Tamil; base Qwen3-ASR does not support Tamil. |
| Tamil/Hindi use **Indic fine-tuned Whisper** models; English uses large-v3-turbo | Best measured local accuracy for the target languages. |
| Timestamps use a **VAD-region backbone**; word timestamps only for base Whisper | Indic fine-tunes have unreliable timestamp tokens (documented failure mode). |
| Cloud changed to **local-first, opt-in fallback** (Sarvam Saaras v4 / OpenAI) | Stakeholder decision; only for Tamil/mixed if local misses target and approval is given. |
| Schedule re-planned around **no availability 1–5 Dec** | 11 working days, not 17. Diarization is now a stretch item. |
| Diarization (speaker labels) is **optional and likely deferred** | Explained to stakeholder; Should-priority, high CPU cost, not needed for core value. |
| Tamil accuracy target flagged: local best is ~20–25% WER, not 15% | Measured public benchmarks; requires a revised success measure or approved cloud fallback. |

---

## 1. Executive summary

Build a **local-first Python agent** that accepts one recording or a batch, detects the spoken
language, transcribes it in the original language with timestamps, optionally labels speakers,
marks low-confidence passages, and writes **one PDF and one TXT report per recording**.

**Language scope (rev 3):** the product covers the PRD's **10 languages** —
**English, Tamil, Hindi, Spanish, French, German, Portuguese, Italian, Arabic, Mandarin
(Simplified Chinese)** — plus code-switched **English–Tamil** and **English–Hindi**. English,
Tamil and Hindi are the **priority languages** with dedicated fine-tuned models; the other seven
are served by the base local Whisper model and reported with honest accuracy numbers. Tamil and
Hindi are spoken by the primary users and are the quality focus.

The recommended implementation is:

- **Decode:** PyAV (bundled FFmpeg libraries; no system `ffmpeg` required).
- **Voice activity / chunking:** Silero VAD (ONNX, bundled with `faster-whisper`). VAD speech
  regions are also the **timestamp backbone**, so timestamps stay accurate even with models
  whose timestamp tokens are unreliable.
- **Language ID:** aggregate over several windows; classify the 10 languages and the mixed cases;
  route to the matching ASR model. Low confidence is flagged, never guessed silently.
- **ASR — per-language router (CPU `int8`), local-first:**
  - **English:** `large-v3-turbo` (best speed/accuracy balance; word timestamps supported).
  - **Hindi:** IndicWhisper-Hindi or `vasista22/whisper-hindi-*` fine-tune (medium preferred
    for CPU); benchmark against `large-v3`/turbo.
  - **Tamil:** `vasista22/whisper-tamil-medium` (primary) or `whisper-tamil-small` (speed
    fallback). These are Whisper fine-tunes, converted to CTranslate2 for `faster-whisper`.
  - **Spanish, French, German, Portuguese, Italian, Arabic, Mandarin:** base `large-v3` (or
    `large-v3-turbo` where speed matters), driven by LID. Local is the main engine for these too.
  - **Mixed English–Hindi:** `Whisper-Hinglish-preview` if its licence is acceptable; otherwise
    `large-v3` with per-chunk LID.
  - **Mixed English–Tamil:** local best-effort (Tamil model + English chunks).
  - **Base Qwen3-ASR is excluded:** it does not support Tamil (base model scores >120% WER),
    and its forced aligner does not cover Tamil or Hindi.
- **Cloud accuracy backstop (opt-in, per job):** local is the **main engine for every language**.
  The backstop is available for an approved **eligibility list** — **Tamil, en–ta, Hindi, en–hi,
  and the 10 most-used world languages** (see §2.5) — for any file that needs higher accuracy than
  the local model delivers. It is off by default, enabled per job, and never automatic or silent.
  Higher Tamil accuracy is obtained this way (Sarvam Saaras v4 `codemix`); OpenAI `gpt-transcribe`
  is the generic backup.
- **Timestamps:** VAD region start/end for all models; word timestamps enabled only for base
  Whisper models. Indic fine-tunes are trained with timestamp prediction disabled, so forcing
  timestamp tokens can derail decoding — do not rely on them.
- **Diarization (Should, optional):** `pyannote.audio` 4.0 `community-1`, feature-flagged and
  degradable. Given the shortened schedule it is a **stretch item**, not on the critical path.
- **Reports:** HTML template → PDF via Playwright/Chromium (correct Tamil/Devanagari/Arabic/
  Mandarin shaping, RTL for Arabic); plain UTF-8 TXT renderer. Canonical JSON kept internally.
- **Interface:** Typer CLI (primary, testable) + a small Gradio web app (demo-friendly).
- **State:** SQLite + a local artifact store; per-file error isolation and resumable batches.
- **Privacy:** local processing by default, no telemetry, no audio upload unless an explicit
  per-job opt-in is approved and enabled.

**Hard constraints:**

1. **Demo machine is CPU-only** (Intel Core Ultra 9 285H, 16 cores, 32 GB RAM, Intel Arc 140T
   iGPU, no CUDA) and has **no `ffmpeg` on PATH**. Target: a 1-hour recording in **≤ 45 minutes**
   (RTF ≤ 0.75; stretch ≤ 30 min / RTF ≤ 0.5); measure, do not assume.
2. **Only 11 working days remain** because the stakeholder is unavailable **1–5 Dec**. Core
   pipeline and reports must be working by **30 Nov**; the mid-point pack is prepared **5–6 Dec**.
3. **Tamil accuracy:** the PRD's 15% WER target is **not achievable locally** with current open
   models on read speech — best local results are roughly **20–25% WER / 5–8% CER**. Decision
   (26 Nov): **use the cloud backstop for higher Tamil accuracy** (Sarvam Saaras v4), with local as
   the main engine and its lower accuracy clearly flagged. Tamil is on the backstop-eligible list.
4. **10 languages:** breadth is met with the base local model for the seven non-priority languages;
   only en/ta/hi get dedicated fine-tuned models within this schedule. Accuracy for the extended
   seven is reported honestly and is **not** promised at the priority-language level.

**Delivery strategy:** core (priority en/ta/hi → PDF/TXT; extended languages via the base local
model) by **30 Nov**; mid-point pack by **6 Dec**;
all Must features by **9 Dec**; freeze **10 Dec**; submit **11 Dec**. Nice-to-haves and
diarization are cut if they threaten the Must scope.

---

## 2. PRD analysis

### 2.1 What is in scope

| Priority | Requirement | Interpretation for build |
|---|---|---|
| Must | Upload one or many files: MP3, WAV, M4A, MP4, OGG, FLAC | Local file picker/CLI; validate by probing, not just extension. Video MP4 is accepted and its audio extracted. |
| Must | Long files split and joined back in order | VAD-based units ≤ 28 s with overlap; absolute timestamps restored; dedupe at seams. |
| Must | Detect language; transcribe in that language with timestamps | Auto LID across the 10 languages + mixed; original script preserved; segment-level timestamps; low-LID-confidence flagged. |
| Must | One report per recording, `[file-name]_transcript`, PDF and TXT | Exactly two files per successful recording; report contains all metadata listed in §4 of the PRD. |
| Should | Speaker labels | Anonymous `SPEAKER_01…`; no identity/name recognition. Graceful "not available" if diarization fails. |
| Should | Batch queue with progress and error log; one failure does not stop the batch | Local persistent job queue, per-file try/except, `errors.csv`/`errors.json`, summary, resume. |
| Should | Confidence score and flags on unclear sections | Segment confidence from ASR (word-level where available); configurable thresholds; flags in PDF, TXT and JSON. |
| Nice | Translation, Word/JSON/subtitles, manual language, summary | Only after Must is complete. JSON and SRT/VTT are cheap by-products of word timestamps. |

**Out of scope:** live/real-time transcription, training a speech model, multi-user web platform,
guaranteed dialect accuracy.

**Language scope (rev 3) — 10 languages + mixed:**

| # | Language | Code | Local model (main engine) | Priority? |
|---|---|---|---|---|
| 1 | English | `en` | Whisper `large-v3-turbo` | **Yes** — dedicated |
| 2 | Tamil | `ta` | `vasista22/whisper-tamil-medium` (small fallback) | **Yes** — dedicated |
| 3 | Hindi | `hi` | IndicWhisper-Hindi / `vasista22/whisper-hindi-*` | **Yes** — dedicated |
| 4 | Spanish | `es` | base `large-v3` / turbo | Extended |
| 5 | French | `fr` | base `large-v3` / turbo | Extended |
| 6 | German | `de` | base `large-v3` / turbo | Extended |
| 7 | Portuguese | `pt` | base `large-v3` / turbo | Extended |
| 8 | Italian | `it` | base `large-v3` / turbo | Extended |
| 9 | Arabic | `ar` | base `large-v3` (RTL script) | Extended |
| 10 | Mandarin (Simplified Chinese) | `zh` | base `large-v3` | Extended |
| — | Mixed English–Tamil | `en+ta` | Tamil model + English regions (best-effort) | Priority mixed |
| — | Mixed English–Hindi | `en+hi` | Whisper-Hinglish-preview or base `large-v3` | Priority mixed |

- The **local engine is the main engine for all 10 languages and both mixed cases**.
- **Cloud is an opt-in backup** available for the confirmed **backstop-eligible list** (see §2.5):
  Tamil, en–ta, Hindi, en–hi, and the 10 most-used world languages. It is used per job with explicit
  consent and for higher accuracy than the local model delivers.
- En/ta/hi are the quality focus; the extended seven are supported locally with honest, reported
  accuracy and no dedicated fine-tuning within this schedule.

### 2.5 Cloud backstop-eligible languages (confirmed 26 Nov)

Local remains the main engine. The **cloud backstop** may be enabled (per job, opt-in) for the
following languages when higher accuracy is required:

| Group | Languages |
|---|---|
| Priority Indic + mixed | **Tamil (`ta`)**, **en–ta**, **Hindi (`hi`)**, **en–hi** |
| 10 most-used world languages | English (`en`), Mandarin Chinese (`zh`), Hindi (`hi`), Spanish (`es`), French (`fr`), Standard Arabic (`ar`), Bengali (`bn`), Portuguese (`pt`), Russian (`ru`), Urdu (`ur`) |

- **Union of the two groups** is the eligibility list; overlaps (Hindi) are listed once.
- **Already in the local product scope:** en, ta, hi, es, fr, pt, ar, zh — the backstop adds accuracy,
  it does not replace local.
- **Cloud-only additions:** Bengali (`bn`), Russian (`ru`), Urdu (`ur`) are not in the local 10, so
  they are reachable **only** via the backstop if a file in those languages is submitted.
- Eligibility is a **capability**, not an instruction: nothing is sent anywhere unless the user
  enables `--allow-cloud` for that job and the language is on this list.

### 2.2 Success measures → how we will verify them

| PRD measure | Target | Verification |
|---|---|---|
| WER on clear speech | English ≤ 10%; Hindi ≤ 15%; Tamil ≤ 15% **via the cloud backstop** | `vtt eval` over a fixed manifest; per-language table in `docs/ACCURACY.md`. |
| Tamil accuracy | Local best is ~20–25% WER / 5–8% CER; the PRD's 15% WER is met by enabling the **cloud backstop (Sarvam Saaras v4)** | Report local WER/CER and the cloud result; the report states which engine produced the text. |
| Extended-language accuracy (es, fr, de, pt, it, ar, zh) | Local base model; **report measured WER/CER honestly**, no 15% promise | Per-language table; the backstop is available for these languages if higher accuracy is needed. |
| Mixed-language accuracy | Best-effort; reported separately, not pooled with pure languages | Per-file WER/CER + qualitative notes; backstop available for en–ta and en–hi. |
| Language detection accuracy | ≥ 95% across the 10 languages + mixed cases | Confusion matrix over the eval manifest. |
| Reports produced per recording | 100% | Assert PDF + TXT exist and are non-empty for every successful file. |
| Batches stopped by one bad file | 0 | Integration test with corrupt/empty/unsupported files; batch continues and logs. |
| Languages tested | **10 languages + 2 mixed** (en, ta, hi, es, fr, de, pt, it, ar, zh; en–ta, en–hi) | Manifest with at least one recording per language and both mixed cases. |
| Cloud backstop | Available, opt-in, local-first; used only for the **backstop-eligible list**, logged per call | Test that it is off by default, requires explicit consent, refuses ineligible languages, and records provider/model/minutes/cost. |
| Cost per audio minute | Measured and reported | Local compute time × configurable $/hour + cloud spend (if any), reported per language and overall. |

### 2.3 Constraints and ambiguities (resolved as assumptions)

| Ambiguity | Assumption / decision |
|---|---|
| "One report per recording" | One PDF + one TXT per recording, not one batch summary. A batch summary is an extra. |
| "Confidence" | ASR model confidence, not a statistical guarantee of correctness. Displayed as a score plus flagged segments. |
| "Speaker labels" | Anonymous cluster labels, not speaker identification. No voiceprint/name matching in release one. |
| "Date" in report | Recording date from container metadata if present, else file-modified date; label the source. Processing date is shown separately. |
| "Report ID" | Generated unique ID `VTT-YYYYMMDD-XXXXXX`; input SHA-256 shown for traceability. |
| "Reasonable time" | ≤ 45 min for a 1-hour file on the demo machine (RTF ≤ 0.75; stretch 30 min / 0.5). Measured, not assumed. |
| Languages | **10 languages** — English, Tamil, Hindi, Spanish, French, German, Portuguese, Italian, Arabic, Mandarin — plus mixed en–ta and en–hi. En/ta/hi are priority (dedicated models); the other seven use the base local model. |
| Tamil accuracy | Local open models reach ~20–25% WER / 5–8% CER on read speech, not 15% WER. **Decision:** meet the 15% target by enabling the cloud backstop (Sarvam) for Tamil; local stays best-effort and flagged. |
| Cloud use | **Local is the main engine for every language.** Cloud is an **opt-in backup** available for the confirmed backstop-eligible list (§2.5); disabled by default, per job, never silent. |
| Speaker labels | Anonymous `SPEAKER_01…` cluster labels, **not** names or identity. Optional Should feature; likely deferred due to the shortened schedule. |
| Availability | Stakeholder unavailable **1–5 Dec**; plan front-loads core work before 30 Nov and uses 5–6 Dec for the mid-point pack. |
| Report branding | Neutral professional template with configurable organisation name/logo; A4 PDF + UTF-8 TXT. |

### 2.4 PRD open questions — answered 26 Nov

| Question | Answer | Impact on plan |
|---|---|---|
| Priority languages? | **English, Tamil, Hindi are priority** within a **10-language** product (plus mixed en–ta and en–hi); the other seven are Spanish, French, German, Portuguese, Italian, Arabic, Mandarin. | Per-language model router. Dedicated fine-tuned models for en/ta/hi; base local model for the rest. |
| May audio go to outside services? | **Keep everything local if possible**, otherwise allow an **opt-in** fallback. | The **local engine is the main engine for every language.** Cloud is disabled by default and usable as a backup for the **backstop-eligible list** only, per job with explicit consent. |
| Budget for outside services? | Not stated; assume **$0** for the core build. If approved, cap eval/demo at **$50** and log every call. | Cloud backstop for Tamil, en–ta, hi, en–hi and the 10 most-used languages. Sarvam Saaras v4 is ~₹0.49/min (~$0.006/min); OpenAI `gpt-transcribe` is $0.0045/min. Verify before use. |
| Speaker identification in release one? | Stakeholder did not understand the question; explained below. | Treat as **optional**: anonymous labels only, no names; likely deferred. |
| Report format/branding? | **Yes** to neutral template with optional org name/logo. | A4 PDF + UTF-8 TXT; branding configurable, neutral default. |
| Demo machine? | **This laptop** (CPU-only). | No CUDA; benchmark CPU int8; target RTF ≤ 0.75 (stretch 0.5). |
| Availability? | **Unavailable 1–5 Dec.** | Front-load core + reports before 30 Nov; mid-point pack 5–6 Dec. |
| Tamil accuracy target? | **Decided:** 15% WER via the cloud backstop; local best is ~20–25% WER and is flagged. | Tamil is on the backstop-eligible list; enabling the backstop gives the higher-accuracy transcript. |
| Which languages use the cloud backstop? | **Decided:** Tamil, en–ta, Hindi, en–hi, plus the 10 most-used world languages (en, zh, hi, es, fr, ar, bn, pt, ru, ur). | See §2.5. Eligibility is a capability; nothing is sent unless the user opts in per job. |

**What "speaker labels" means (question 4):** when two or more people talk, the transcript can
show *who spoke when* as anonymous labels:

```
[00:00:03] SPEAKER_01: Hello, can you hear me?
[00:00:07] SPEAKER_02: Yes, I can.
```

It does **not** know names or identify people; it only clusters voices into "Speaker 1",
"Speaker 2". It is a **Should** feature in the PRD, adds significant CPU time, and is **not
required** for a useful transcript. Recommendation: implement only if the Must features are
finished by 8 Dec; otherwise ship without labels and state that in the report's quality notes.
No decision is needed now.

---

## 3. Environment findings and implications

Checked on the current Windows machine on 26 Nov 2026:

| Item | Finding | Implication |
|---|---|---|
| CPU | Intel Core Ultra 9 285H, 16 cores / 16 threads | `faster-whisper` CPU `int8` with `cpu_threads=16`; expect turbo to be usable, large-v3 slow. |
| RAM | 32 GB | Enough for 1–3 h audio and a router caching 2–4 int8 models; avoid duplicate copies. |
| GPU | Intel Arc 140T iGPU (no CUDA) | No CUDA path. Optional later spike: OpenVINO or whisper.cpp Vulkan. |
| Disk | C: 200 GB free, D: 1.3 TB free | Store models/artifacts on D:; C: is fine for the venv. |
| `ffmpeg` | Not on PATH | Use PyAV (bundled FFmpeg libs) as primary decoder; `imageio-ffmpeg` as fallback. |
| Python | 3.12.9 | Supported by the proposed stack; pin versions in `pyproject.toml`. |
| Availability | Stakeholder unavailable **1–5 Dec** | Only 11 working days; core and reports must be done by 30 Nov. |
| Tamil model | `vasista22/whisper-tamil-medium` (~769M) / small (~244M) | Convert to CTranslate2 int8; medium for accuracy, small for speed. Timestamp tokens are unreliable — use VAD region timestamps. |
| Hindi model | IndicWhisper-Hindi / `vasista22/whisper-hindi-*` (medium preferred) | Convert to CTranslate2; benchmark vs large-v3-turbo. |
| Model RAM | ~0.5–1.6 GB per model int8 | 32 GB is sufficient for a router with 2–4 models loaded lazily. |

**Performance plan:** on day one, benchmark the local paths on 5-minute samples:
`large-v3-turbo` (English), Tamil-medium/small, Hindi-medium, and base `large-v3`
(representing the extended languages). Measure RTF, load time and peak RAM. If a path
misses RTF ≤ 0.75, try the smaller variant (Tamil-small, Hindi-medium), then the Arc/OpenVINO
spike. Record measured RTF in reports and `docs/ACCURACY.md`; never claim an unmeasured speed.

**Model preparation:** download the fine-tuned Whisper checkpoints **plus the base model** used for
the extended languages, convert them with `ct2-transformers-converter --quantization int8`, and
cache the converted models under `data/models/`. (Base `large-v3`/`large-v3-turbo` are already
CTranslate2-native in `faster-whisper`, so they need no conversion.) This is a one-time setup step;
document it in `scripts/fetch_models.py` and the README. Verify that `faster-whisper` loads each
converted model and returns segment logprobs.

Note: `vasista22/whisper-tamil-medium` and `vasista22/whisper-hindi-*` are on Hugging Face and can
be converted directly. **IndicWhisper checkpoints are distributed by AI4Bharat as per-language
downloads, not on the HF Hub**; `fetch_models.py` must download/unzip them into
`data/models/indicwhisper-hi-medium/` (or use a `vasista22` Hindi checkpoint if that is simpler).
The logical model name in config is resolved to a local path.

---

## 4. Solution architecture

### 4.1 Principles

1. **Local-first and private by default.** No network calls at runtime except explicit model
   downloads during setup and the explicit, opt-in cloud backstop.
2. **One file is the unit of failure.** Every stage is wrapped per file; a failure writes an
   error row and the batch continues.
3. **Canonical intermediate representation.** All outputs (TXT, PDF, future Word/JSON/SRT)
   render from one versioned JSON transcript, so formats cannot drift.
4. **Engine abstraction.** LID, ASR and diarization sit behind small interfaces so the 6 Dec
   model decision can change an engine without rewriting the pipeline or reports.
5. **Deterministic, traceable reports.** Report ID, input hash, model revision, settings and
   pipeline version are recorded in every report.
6. **Degrade, don't fail.** Missing diarization, low LID confidence or a weak language produces
   a warning and a usable report, not a failed job.

### 4.2 Component diagram

```
┌──────────────────────────────┐      ┌──────────────────────────────┐
│  CLI (Typer)                 │      │  Gradio web UI (localhost)   │
│  vtt transcribe / batch /    │      │  upload, progress, download  │
│  report / eval / delete      │      │  error log                   │
└──────────────┬───────────────┘      └──────────────┬───────────────┘
               └──────────────────┬──────────────────┘
                                  ▼
                    ┌──────────────────────────┐
                    │  Job service / queue     │
                    │  SQLite (WAL), resume    │
                    └────────────┬─────────────┘
                                 ▼
        ┌────────────────────────────────────────────────────┐
        │  Per-file pipeline                                  │
        │                                                    │
        │  ingest → decode → VAD regions → LID → router      │
        │      → per-language ASR → merge → confidence       │
        │      → diarize (optional) → canonical JSON         │
        │      → TXT + PDF → store                           │
        └────────────────────────────────────────────────────┘
                                 │
                    ┌────────────┴────────────┐
                    ▼                         ▼
          data/reports/...            SQLite metadata
          PDF, TXT, JSON              jobs, files, segments,
                                      speakers, errors, evals
                                 │
                    ┌────────────┴────────────┐
                    ▼                         ▼
             eval harness               docs/ACCURACY.md
             (WER/CER/LID/RTF/cost)
```

### 4.3 Pipeline stages in detail

#### Stage 0 — Ingest and validate

- Accept `.mp3 .wav .m4a .mp4 .ogg .flac` (case-insensitive); reject others with a clear message.
- Probe with PyAV: container, audio stream presence, codec, sample rate, channels, duration.
  Reject files with no audio stream, zero duration, or duration > configurable max (default 4 h).
- Copy the original into `data/uploads/{job_id}/` under a UUID name; keep the original filename
  in the DB. Never use the uploaded name directly as a path.
- Compute SHA-256, size, duration; record in `files`.
- Reject empty/corrupt files at this stage so later stages never see them.
- **Security:** sanitise report filenames (remove `<>:"/\|?*` and control characters), cap length,
  and keep all artifacts under `data/`.

#### Stage 1 — Decode and normalise

- Decode with PyAV to **16 kHz, mono, PCM s16le WAV** in `data/work/{file_id}/audio.wav`.
- Use FFmpeg resampler; handle stereo downmix, odd sample rates, and video containers.
- Fallback decoder: `imageio-ffmpeg` binary if PyAV fails on an exotic codec.
- Do not apply aggressive noise reduction by default (it can hurt ASR); optional loudness
  normalisation (`loudnorm`) behind a config flag.
- Record decode time and the resulting duration; mismatch > 1 s is a warning.

#### Stage 2 — VAD, regions and chunk plan

- Run Silero VAD (ONNX) over the normalised audio with:
  `min_silence_duration_ms=500`, `min_speech_duration_ms=250`, `speech_pad_ms=200`.
- **Speech regions are the timestamp backbone.** Each region has an absolute `start_s`/`end_s`;
  these times are trusted even when the ASR model's timestamp tokens are not.
- Build the chunk plan according to the routed model:
  - **Timestamp-capable models (base Whisper, English):** group regions into chunks of **≤ 28 s**,
    preferring boundaries in silence; enable word timestamps.
  - **Indic fine-tunes (Tamil/Hindi):** one ASR call per VAD region (merge adjacent regions only
    when the gap is < 0.3 s and the total is < 15 s). Assign the region's start/end to the output;
    do **not** request timestamp tokens (the fine-tunes were trained with timestamp prediction
    disabled and can derail).
- If a single region exceeds 28 s, split at the lowest-energy point within the last 5 s of the
  window; keep **0.5–1.0 s overlap** and dedupe the text at the seam.
- Every unit carries `index`, `start_sample`, `end_sample`, `start_s`, `end_s`, `overlap_prev_s`.
- If VAD finds no speech: produce a report with a "no speech detected" quality note and an empty
  transcript (still a valid report), rather than crashing.
- Unit count is the denominator for progress reporting.

#### Stage 3 — Language identification and model routing

- Primary: `faster-whisper` language detection (from a base Whisper model) over the first 3
  regions, or evenly spaced regions for long files, aggregating probability by speech duration.
- Report the top language, probability and runner-up. If top probability < 0.60:
  flag `uncertain_language`; optionally run GlotLID/MMS-LID as a tie-breaker.
- Supported set is the **10 product languages** plus the two mixed cases. Anything else is flagged
  `unsupported_language` and still attempted with the closest model (usually English/turbo).
- Priority languages are `en`, `ta`, `hi`; the extended set is `es`, `fr`, `de`, `pt`, `it`, `ar`,
  `zh`. Extended languages use the base local Whisper model (no dedicated fine-tune).
- Mixed language: run LID per region. If two languages each exceed 30% of speech duration,
  set `mixed=true`, report the primary language and list detected languages. Route each region
  to its own model where confidence is high; otherwise use the mixed-language model.
- Manual override (`--language` with any of the 10 codes, or a UI dropdown) skips LID and is
  recorded in the report.
- Map codes to names/scripts: English (Latin), Tamil (Tamil), Hindi (Devanagari), Spanish/French/
  German/Portuguese/Italian (Latin), Arabic (Arabic, **RTL**), Mandarin (Han, CJK). Arabic needs
  RTL handling in the report; Mandarin needs no intervening spaces when joining.

**Router**

| Detected | Model (local, main engine) | Timestamp mode |
|---|---|---|
| `en` | `large-v3-turbo` | Word timestamps + VAD regions |
| `hi` | IndicWhisper-Hindi / `vasista22/whisper-hindi-*` (medium preferred) | VAD region timestamps |
| `ta` | `vasista22/whisper-tamil-medium` (small fallback) | VAD region timestamps |
| `es` `fr` `de` `pt` `it` `zh` | base `large-v3` (turbo acceptable for speed) | Word timestamps + VAD regions |
| `ar` | base `large-v3` | Word timestamps + VAD regions |
| `en+hi` | `Whisper-Hinglish-preview` if licence OK, else `large-v3` | Word timestamps if base Whisper |
| `en+ta` | Local Tamil model + English regions; best-effort | VAD region timestamps |
| unsupported | `large-v3-turbo` + warning | Word timestamps |

- Load models lazily and cache them; never load all models for a single-language file.
- Record the actual model used per file in the report and DB.
- **Cloud backstop:** a file is marked `cloud_backstop_eligible` when its language is on the
  confirmed eligibility list (§2.5) **or** local accuracy is above target. With explicit opt-in the
  job may re-transcribe via cloud (Sarvam for Indic/Tanglish, OpenAI as generic backup). Local
  remains the default; the backstop never runs automatically and never runs for ineligible languages.

#### Stage 4 — ASR (per-language router)

- The router selects one `faster-whisper` `WhisperModel` per language, loaded lazily and cached:
  `device="cpu"`, `compute_type="int8"`, `cpu_threads=16`, `num_workers=1`.
- Models: `large-v3-turbo` (English), IndicWhisper/vasista22 Hindi, vasista22 Tamil medium/small,
  and base `large-v3` for the extended languages (es/fr/de/pt/it/ar/zh) and mixed cases.
  Fine-tunes are converted to CTranslate2 once (`ct2-transformers-converter --quantization int8`)
  and loaded from `data/models/`.
- Common settings: `beam_size=5`, `temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]`,
  `condition_on_previous_text=False`, `no_speech_threshold=0.6`,
  `compression_ratio_threshold=2.4`.
- Timestamp settings:
  - Base Whisper (English): `word_timestamps=True`; use words for precise segment times.
  - Indic fine-tunes: `word_timestamps=False`; assign the VAD region start/end. Do not enable
    timestamp tokens — the fine-tunes are trained without them and may hallucinate or derail.
- Transcribe each unit independently (prevents cross-unit hallucination/loops), with the routed
  language hint.
- Capture `avg_logprob`, `no_speech_prob`, `compression_ratio` for every segment; word
  probabilities only when available.
- Progress callback after each unit; check the cancel flag between units.
- If a model fails to load, fall back to `large-v3-turbo` with a prominent `model_fallback` flag
  in the report; never fail the file silently.

#### Stage 5 — Merge units

- Offset all times by the unit's absolute start. For region-timestamp models, the segment's
  start/end is the VAD region; for base Whisper, use word timestamps.
- **Overlap dedupe:** compare the last ~20 normalised tokens of the previous unit with the first
  ~20 of the next inside the overlap window; drop the duplicated prefix from the later unit
  (fuzzy match, e.g. `rapidfuzz`), never drop non-overlapping content. Tamil/Hindi are
  space-delimited, so token comparison is straightforward.
- Enforce monotonic, non-overlapping segment times; clamp end ≥ start.
- Merge adjacent segments if same speaker, gap < 0.4 s, and the previous segment does not end a
  sentence.
- Preserve the model's original punctuation and script. Join with normal spaces for en/ta/hi and
  the extended Latin/Arabic/Hebrew-style languages; do **not** insert spaces for Mandarin (CJK).
- Keep word timestamps when available (English/base Whisper) for future SRT/VTT; omit them
  cleanly for region-timestamp models rather than inventing times.

#### Stage 6 — Diarization (optional, Should)

- Backend: `pyannote.audio` 4.0 pipeline `pyannote/speaker-diarization-community-1`
  (MIT code, CC-BY-4.0 weights; gated download requires accepting terms and `HF_TOKEN`).
- Run on the full normalised audio (not per chunk) to keep speaker clusters consistent.
- Use exclusive diarization if available; otherwise assign each ASR segment to the speaker with
  maximum temporal overlap. Mark segments with > 1 significant overlapping speaker as `overlap`.
- Map clusters to stable labels `SPEAKER_01…` ordered by first appearance.
- If the model/token/CPU budget is unavailable: log a warning, set
  `speakers_available=false`, and still produce the report with a quality note. Never fail the
  file because diarization failed.
- CPU cost: measure; for a 1-hour file this may add 10–20 min. Run diarization only when enabled
  (default off everywhere; demo only if it is actually implemented).

#### Stage 7 — Confidence and quality

Compute per word, segment and file:

| Signal | Rule (default) | Output |
|---|---|---|
| Word confidence | Whisper word `probability`, when available | `low_word` if < 0.35 |
| Segment confidence | `exp(avg_logprob)` clipped to 0–1; if word probs exist, duration-weighted mean | 0–1 score |
| Segment low flag | `avg_logprob < -1.0` OR `no_speech_prob > 0.6` OR ≥ 20% low words (when known) | `low_confidence` |
| Hallucination risk | `compression_ratio > 2.4` or repeated n-gram loop | `possible_hallucination` |
| Silence/noise | VAD speech ratio < 10% or long non-speech gaps | `sparse_speech` / `noisy` |
| Language | LID probability < 0.60 | `uncertain_language` |
| Mixed language | two languages > 30% each | `mixed_language` |
| Model fallback | routed model failed, turbo used | `model_fallback` |
| Cloud backstop | language on the eligibility list or local accuracy above target | `cloud_backstop_eligible` |
| Diarization | no speakers / overlap | `speakers_unavailable` / `overlap` |

- File confidence = duration-weighted mean of segment scores; display as a percentage and a band
  (High ≥ 85%, Medium 70–84%, Low < 70%).
- Thresholds live in config, not code.
- Flags **annotate** text; they never delete or rewrite it.

#### Stage 8 — Render outputs

- Write canonical JSON atomically (`segments.json`), then TXT, then PDF.
- Validate that both report files exist, are non-empty, and contain the report ID before marking
  the file `done`.
- Save paths and byte sizes in `reports`; update job counters.
- Clean intermediate audio according to retention policy (default: delete `work/` audio after
  reports succeed; keep uploads for 30 days or until deletion).

---

## 5. Technology decisions

| Layer | Choice | Why | Alternatives considered |
|---|---|---|---|
| Language | Python 3.12 | Best ASR/report ecosystem; matches machine. | Node (weaker ASR tooling). |
| ASR runtime | `faster-whisper` (CTranslate2) | CPU int8, logprobs, fine-tune conversion, mature. | whisper.cpp (weaker JSON/timestamps), Qwen3-ASR (**excluded: no Tamil support**), Transformers pipeline (slower on CPU). |
| English model | `large-v3-turbo` | ~8× faster than large; strong English; word timestamps. | `large-v3` (accuracy reference), `medium` (CPU fallback). |
| Hindi model | IndicWhisper-Hindi / `vasista22/whisper-hindi-*` (medium preferred) | Fine-tuned on Indic speech; much better than base Whisper. | Base large-v3 (15–29% WER), Whisper-Hinglish-preview (strong but large/slow). |
| Tamil model | `vasista22/whisper-tamil-medium` (small fallback) | Best practical local Tamil option; ~20–25% WER / 5–8% CER on read speech. | Base Whisper large-v3 (~48% WER), Tamil-ASR-Qwen3 (no timestamps, CPU-heavy), cloud Sarvam. |
| Extended-language model (es/fr/de/pt/it/ar/zh) | base `large-v3` (turbo acceptable) | No fine-tune needed; Whisper is strong on these; keeps the 10-language breadth with one shared model. | Per-language fine-tunes (out of time budget), cloud-only for breadth (against local-first policy). |
| Mixed models | Hinglish-preview (en–hi), Tamil+English routing (en–ta) | Best local options; mixed is inherently harder and flagged best-effort. | Base large-v3, cloud Sarvam `codemix` (opt-in backstop). |
| LID | Whisper LID + GlotLID fallback | No extra model in the common case; fallback for short clips. | MMS-LID, VoxLingua107, GlotLID only. |
| VAD | Silero VAD ONNX | Bundled with faster-whisper; fast on CPU; timestamp backbone. | WebRTC VAD (weaker), pyannote VAD (torch). |
| Decode | PyAV | Bundles FFmpeg; no system ffmpeg; handles video containers. | System ffmpeg, `imageio-ffmpeg`, librosa/audioread. |
| Diarization | pyannote.audio 4.0 `community-1` — **stretch** | Best open pipeline; language-agnostic; but CPU cost and no schedule room. | NVIDIA Sortformer (GPU), sherpa-onnx (more setup), no diarization. |
| PDF | Jinja2 HTML + Playwright Chromium | Correct Tamil/Devanagari/Arabic/CJK shaping incl. Arabic RTL, CSS page headers/footers, selectable text. | WeasyPrint (GTK install on Windows), ReportLab (complex-script shaping gaps), fpdf2 (layout work). |
| TXT | Custom renderer | Full control of metadata, timestamps, flags, encoding. | Jinja2 text template. |
| DB | SQLite (stdlib `sqlite3`, WAL) | Zero-ops, sufficient for local queue/metadata. | JSON files (no queries), Postgres (overkill). |
| CLI | Typer + Rich | Fast to build, good help/progress. | argparse (more boilerplate). |
| UI | Gradio | Fast local batch UI with progress and downloads. | Streamlit, FastAPI + custom frontend (too slow for 17 days). |
| Config | pydantic-settings + YAML | Validated config, env overrides for secrets. | plain dict/JSON. |
| Eval | `jiwer`, `rapidfuzz`, `pandas` | Standard WER/CER + fuzzy matching for seams. | custom Levenshtein (reinventing). |
| Tests | pytest | Standard. | unittest. |
| Packaging | `pyproject.toml` + `uv`/venv | Reproducible install; Windows-friendly. | conda (heavier). |
| Cloud backstop (eligibility list §2.5) | **Sarvam Saaras v4** (Tamil/mixed) and OpenAI `gpt-transcribe` (generic), opt-in | Backup only, never the main engine; Sarvam supports Tamil + Tanglish `codemix` (~₹0.49/min); OpenAI ~$0.0045/min. | Deepgram/AssemblyAI/Azure (add adapters only if approved). |

**Deliberately avoided:** Celery/Redis (no need for a broker), Docker (optional, not required for
the demo), a database server, a multi-user auth system, and any runtime network dependency except
the explicit, opt-in cloud backstop.

---

## 6. Repository and module layout

```
voice_to_text/
├─ pyproject.toml
├─ README.md
├─ .env.example
├─ .gitignore
├─ PLAN.md                      # this document
├─ config/
│  └─ default.yaml
├─ src/vtt/
│  ├─ __init__.py
│  ├─ cli.py                    # Typer entry point: transcribe, batch, report, eval, delete, doctor
│  ├─ config.py                 # pydantic settings + YAML loading
│  ├─ logging.py                # per-job/per-file log files, console
│  ├─ models.py                 # dataclasses/pydantic: Job, FileRecord, Segment, Report, LidResult...
│  ├─ db.py                     # sqlite3 schema, migrations, repositories
│  ├─ ingest.py                 # extension allowlist, probing, hashing, copy
│  ├─ audio.py                  # PyAV decode, duration, waveform helpers
│  ├─ vad.py                    # Silero VAD wrapper, speech regions
│  ├─ chunking.py               # region → chunk plan, overlap, absolute offsets
│  ├─ lid.py                    # Whisper aggregate LID, GlotLID fallback, mixed detection
│  ├─ asr/
│  │  ├─ base.py                # ASRBackend protocol + result types
│  │  ├─ router.py              # language/mixed → model + timestamp mode
│  │  ├─ faster_whisper.py      # base Whisper backend (English, fallback)
│  │  ├─ indic_whisper.py       # Tamil/Hindi fine-tune loader + region timestamps
│  │  ├─ hinglish.py            # en–hi mixed backend (if licence OK)
│  │  ├─ sarvam_cloud.py        # opt-in Tamil/Tanglish fallback
│  │  └─ openai_cloud.py        # opt-in generic fallback
│  ├─ merge.py                  # overlap dedupe, timestamp normalisation, language-aware join
│  ├─ confidence.py             # word/segment/file scores + flags
│  ├─ diarize.py                # pyannote wrapper, segment assignment, graceful failure
│  ├─ quality.py                # quality notes aggregation
│  ├─ report/
│  │  ├─ builder.py             # canonical report model → TXT/PDF
│  │  ├─ txt.py
│  │  ├─ pdf.py                 # Playwright Chromium print-to-PDF
│  │  └─ templates/report.html.j2
│  ├─ pipeline.py               # per-file orchestration, stage timing, error taxonomy
│  ├─ batch.py                  # job queue, workers, progress, resume, summary
│  ├─ storage.py                # paths, retention, safe filenames, atomic writes
│  └─ eval/
│     ├─ manifest.py
│     ├─ metrics.py             # WER/CER/LID, normalisation
│     └─ run.py
├─ app.py                       # Gradio UI
├─ tests/
│  ├─ unit/
│  ├─ integration/
│  └─ fixtures/                 # short generated/consented clips
├─ eval/
│  ├─ manifest.jsonl
│  ├─ audio/                    # gitignored
│  └─ references/
├─ scripts/
│  ├─ setup.ps1
│  ├─ fetch_models.py            # download base + Indic checkpoints
│  ├─ convert_models.py          # HF Whisper → CTranslate2 int8
│  ├─ make_test_audio.py
│  └─ run_eval.ps1
├─ assets/
│  ├─ logo-placeholder.png
│  └─ fonts/                    # optional bundled Noto fonts
└─ docs/
   ├─ ARCHITECTURE.md
   ├─ USER_GUIDE.md
   ├─ PRIVACY.md
   ├─ ACCURACY.md
   ├─ MARKET_ANALYSIS.md
   ├─ DEMO_SCRIPT.md
   ├─ STATUS.md                 # handover state for the 1–5 Dec break
   └─ DECISIONS.md              # ADR log (one short entry per major choice)
```

---

## 7. Data model and storage

### 7.1 SQLite schema (core tables)

```sql
CREATE TABLE jobs (
  id TEXT PRIMARY KEY,              -- job_<uuid>
  created_at TEXT NOT NULL,
  started_at TEXT, finished_at TEXT,
  status TEXT NOT NULL,             -- queued|running|completed|completed_with_errors|cancelled|failed
  source TEXT NOT NULL,             -- cli|ui
  input_count INTEGER NOT NULL,
  succeeded INTEGER DEFAULT 0,
  failed INTEGER DEFAULT 0,
  cancelled INTEGER DEFAULT 0,
  config_json TEXT NOT NULL,        -- snapshot for reproducibility
  notes TEXT
);

CREATE TABLE files (
  id TEXT PRIMARY KEY,              -- file_<uuid>
  job_id TEXT NOT NULL REFERENCES jobs(id),
  original_name TEXT NOT NULL,
  stored_path TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  duration_s REAL,
  container TEXT, audio_codec TEXT,
  status TEXT NOT NULL,             -- queued|decoding|transcribing|diarizing|reporting|done|failed|cancelled
  progress REAL DEFAULT 0,
  language TEXT, language_confidence REAL, mixed_language INTEGER DEFAULT 0,
  model TEXT, compute_type TEXT,
  processing_s REAL, rtf REAL, cost_usd REAL,
  error_type TEXT, error_message TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);

CREATE TABLE segments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  file_id TEXT NOT NULL REFERENCES files(id),
  idx INTEGER NOT NULL,
  start_s REAL NOT NULL, end_s REAL NOT NULL,
  text TEXT NOT NULL,
  speaker TEXT,
  confidence REAL,
  avg_logprob REAL, no_speech_prob REAL, compression_ratio REAL,
  flags_json TEXT
);

CREATE TABLE speakers (
  file_id TEXT NOT NULL REFERENCES files(id),
  label TEXT NOT NULL,
  first_seen_s REAL,
  speech_s REAL,
  PRIMARY KEY (file_id, label)
);

CREATE TABLE reports (
  file_id TEXT NOT NULL REFERENCES files(id),
  report_id TEXT NOT NULL,
  format TEXT NOT NULL,             -- pdf|txt|json
  path TEXT NOT NULL,
  bytes INTEGER,
  generated_at TEXT NOT NULL,
  pipeline_version TEXT NOT NULL,
  PRIMARY KEY (file_id, format)
);

CREATE TABLE errors (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT, file_id TEXT,
  stage TEXT NOT NULL,
  error_type TEXT NOT NULL,
  message TEXT NOT NULL,
  traceback TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE eval_runs (
  id TEXT PRIMARY KEY, created_at TEXT,
  model TEXT, config_json TEXT, notes TEXT
);

CREATE TABLE eval_items (
  run_id TEXT REFERENCES eval_runs(id),
  item_id TEXT, language TEXT, reference_path TEXT,
  hypothesis TEXT, wer REAL, cer REAL, lid_correct INTEGER,
  rtf REAL, processing_s REAL, cost_usd REAL,
  PRIMARY KEY (run_id, item_id)
);
```

### 7.2 Artifact layout

```
data/
├─ app.sqlite3
├─ uploads/{job_id}/{uuid}_{safe_original_name}
├─ work/{file_id}/audio.wav
├─ work/{file_id}/segments.json
├─ reports/{job_id}/{stem}_transcript.pdf
├─ reports/{job_id}/{stem}_transcript.txt
├─ reports/{job_id}/{stem}_transcript.json      # canonical, internal/optional download
├─ jobs/{job_id}/errors.csv
├─ jobs/{job_id}/errors.json
├─ jobs/{job_id}/summary.txt
├─ logs/{job_id}/{file_id}.log
└─ archive/{report_id}/...                       # previous versions on overwrite
```

- `data/` is gitignored. Reports are also copied to a user-chosen output directory for the demo.
- Duplicate report names: the PRD mandates `[file-name]_transcript`; overwrite the current file
  but archive the previous version under its report ID. Never silently lose a report.
- Atomic writes: write to `.tmp`, `os.replace()`; validate before marking done.

### 7.3 Canonical JSON schema (v1)

```json
{
  "schema_version": "1.0",
  "report_id": "VTT-20261207-7F3A2C",
  "file": {
    "name": "support_call_ta.mp3",
    "sha256": "...",
    "duration_s": 754.2,
    "recorded_at": "2026-11-20",
    "recorded_at_source": "file_mtime",
    "processed_at": "2026-12-07T10:15:00Z"
  },
  "language": {
    "code": "ta", "name": "Tamil", "confidence": 0.96,
    "mixed": false, "detected": ["ta"], "manual": false
  },
  "speakers": [],
  "segments": [
    {
      "idx": 1, "start_s": 0.0, "end_s": 3.42,
      "text": "வணக்கம், நலமா?",
      "speaker": null, "confidence": 0.88,
      "flags": [],
      "words": []
    }
  ],
  "quality": {
    "confidence": 0.89, "band": "high",
    "low_confidence_segments": 2,
    "speech_ratio": 0.86,
    "flags": ["mixed_language"],
    "notes": ["Segment 42 flagged: low ASR confidence."]
  },
  "processing": {
    "pipeline_version": "0.1.0",
    "backend": "faster-whisper",
    "models_used": ["vasista22/whisper-tamil-medium"],
    "timestamp_mode": "vad_region",
    "compute_type": "int8", "device": "cpu",
    "unit_seconds": 28, "overlap_seconds": 0.5,
    "diarization": null,
    "processing_s": 312.4, "rtf": 0.41,
    "cost_usd": 0.0002, "cost_basis": "local compute only"
  }
}
```

---

## 8. Feature-by-feature implementation plan

Effort assumes one experienced developer; halve for two people working in parallel.

### F1 — Upload one or many files; long files split and joined (Must, ~2.5 days)

**Build**
- Ingest/validation module with extension allowlist + PyAV probe.
- PyAV decode to 16 kHz mono WAV; video MP4 audio extraction.
- Silero VAD + region-aware chunk planner (≤ 28 s; 0.5–1 s overlap; region timestamps for
  Indic fine-tunes, word timestamps for base Whisper).
- Merge module with fuzzy overlap dedupe and monotonic timestamps.
- CLI `vtt transcribe FILE` and multi-file `vtt batch PATH...`.
- UI multi-file upload.

**Edge cases**
- Stereo/48 kHz/8 kHz, MP4 with video, OGG/FLAC, uppercase extensions, spaces/Unicode names.
- Corrupt/truncated file, no audio stream, zero-byte file, 1-second file, 4-hour file.
- A speech region longer than 28 s; a file with no speech; leading/trailing silence.
- Seam duplication: verify no repeated words at 10 random chunk boundaries.

**Acceptance**
- All six formats transcribe end-to-end.
- A 1-hour file completes with **RTF ≤ 0.75 (stretch 0.5)** on this CPU-only laptop, measured
  per language, and < 2 GB peak RAM per model.
- Output segment timestamps are monotonic and within file duration; Tamil/Hindi use VAD region
  times, not fabricated word times.
- One corrupt file in a batch does not stop the others.

### F2 — Language detection + transcription with timestamps (Must, ~2 days)

**Build**
- LID aggregator over multiple regions; confidence; runner-up; mixed-language detection.
- Manual language override (any of the 10 codes: `en, ta, hi, es, fr, de, pt, it, ar, zh`).
- Per-language model router (see §4.3): English turbo, Hindi Indic fine-tune, Tamil fine-tune,
  mixed en–hi / en–ta handling.
- Region timestamps for Tamil/Hindi; word timestamps only for base Whisper.
- Original script preserved (no transliteration, no translation).
- Report and JSON expose language code/name/confidence and the model actually used.

**Edge cases**
- Short clips (< 5 s) where LID is unreliable → flag, still transcribe.
- Code-switching within a file → primary language + `mixed_language` note; route per region where
  confidence is high.
- English–Tamil mixed → best-effort; flag; offer the opt-in cloud backstop for that language.
- Silence/music → no-speech handling.
- Model load failure → fall back to turbo + `model_fallback` flag.

**Acceptance**
- LID accuracy ≥ 95% across the 10 languages + mixed eval manifest.
- Transcript is in the detected language for every eval recording (spot-checked by a speaker).
- English WER ≤ 10%; Hindi WER ≤ 15%; Tamil ≤ 15% WER **via the cloud backstop** (local is best-effort, reported and flagged).
- Extended languages (es/fr/de/pt/it/ar/zh) are transcribed locally with measured WER/CER reported;
  any file needing higher accuracy can use the opt-in backstop (not silently upgraded).
- Mixed-language files are reported separately and flagged; no claim of 15% WER.
- Every segment has start/end timestamps; word timestamps in JSON only when the model supports them.
- Uncertain LID and model fallback are visibly flagged in the report.

### F3 — One report per recording, PDF + TXT (Must, ~2.5 days)

**Build**
- Report model/builder shared by both renderers.
- TXT renderer with metadata header, timestamped transcript, quality notes, processing details.
- HTML/CSS template + Playwright Chromium PDF with A4, page numbers, headers/footers.
- Safe filename generation and atomic writes.
- Report ID generation and input hash.

**Edge cases**
- Complex-script shaping: Tamil, Devanagari, Arabic (RTL) and Mandarin (CJK); font fallback
  (Noto Sans Tamil / Devanagari / Arabic / CJK).
- Very long transcripts (100+ pages), page-break rules, repeated table headers.
- Unicode filenames, duplicate names, missing metadata date.
- Low-confidence highlighting remains readable in greyscale printing.

**Acceptance**
- Exactly one PDF and one TXT per successful recording, named `[stem]_transcript.*`.
- PDF text is selectable and extracts correctly (test `pdftotext` for each script).
- All PRD-required fields present: file name, length, date, report ID, detected language and
  confidence, timestamped transcript, speaker labels (if available), quality notes, processing
  details.
- A 1-hour transcript renders in < 10 s and does not crash on page breaks.

### F4 — Speaker labels (Should, ~1.5 days — **stretch, likely deferred**)

**Decision gate:** start only if every Must feature is green by **8 Dec EOD**. With the 1–5 Dec
absence, the realistic default is to ship without labels and say so in the report.

**Build**
- Optional pyannote `community-1` integration; HF token via env; model cached locally.
- Full-file diarization; assignment by maximum overlap; stable labels by first appearance.
- Report speakers summary and per-segment labels; overlap flag.
- Config/CLI/UI toggle; graceful fallback when unavailable.

**Edge cases**
- One speaker, many speakers, overlapping speech, music/noise, very short turns.
- Model download blocked/offline → `speakers_unavailable` note, no failure.
- CPU time budget for a 1-hour file; allow disabling for batch.

**Acceptance**
- On a 2-speaker test file, ≥ 80% of segments get the correct anonymous label (manual spot-check).
- Labels are consistent across the whole file and shown in both PDF and TXT.
- With diarization disabled/unavailable, the report still succeeds and explains why.

### F5 — Batch queue, progress, error log (Should, ~2 days)

**Build**
- Persistent job + file rows; status transitions; resume after crash.
- Sequential worker by default with a lazy per-language model cache; optional `--workers 2` for
  short files.
- Progress: per-file percent (units done), job aggregate, ETA from measured RTF.
- `errors.csv`/`errors.json` with stage, type, message, timestamp; `summary.txt`.
- Cancel flag checked between chunks/files.
- UI progress table and per-file downloads.

**Edge cases**
- Corrupt file, unsupported extension, no speech, OOM, model missing, report write failure.
- Process killed mid-batch → on restart, `processing` rows become `failed`/retryable; `--resume`.
- Duplicate inputs in one batch; very large batch (100 files) → bounded memory.
- Disk full → fail the file with a clear error, keep prior reports.

**Acceptance**
- Batch of 10 files including 1 corrupt completes with 9 successes and 1 logged error.
- Progress reaches 100% for successes; summary counts match the DB.
- `--resume` does not redo completed files.
- Exit code is 0 for partial success (documented), non-zero only for a job-level failure.

### F6 — Confidence score and low-confidence flags (Should, ~1.5 days)

**Build**
- Segment/file confidence computation and configurable thresholds. Word-level confidence only
  when the model provides it; Tamil/Hindi are flagged at segment level.
- Flags: `low_confidence`, `possible_hallucination`, `uncertain_language`, `mixed_language`,
  `sparse_speech`, `noisy`, `model_fallback`, `overlap`, `speakers_unavailable`.
- PDF: amber highlight + marker + footnote; TXT: `[LOW CONFIDENCE]` prefix.
- Quality notes section with timecodes and counts.

**Edge cases**
- All-low-confidence file (noisy) → still produce a report with a prominent warning.
- Silence-only file → empty transcript, `no_speech` note, no hallucinated text.
- Threshold tuning: document defaults and how to change them.

**Acceptance**
- Every low-confidence segment is visibly marked in both formats.
- File-level confidence and band appear in the summary.
- Quality notes explain each flag and give timecodes.
- Flags never remove or alter transcript text.

### Nice-to-have backlog (only if all Must features are green; likely none in this schedule)

1. **Manual language choice** — already needed for debugging; expose in UI/CLI (cheap).
2. **JSON download** — canonical JSON already exists; expose it.
3. **SRT/VTT subtitles** — only for models with word timestamps (English); ~0.5 day.
4. **Word (.docx)** — render canonical model with `python-docx`; ~1 day.
5. **English translation** — separate translation model/API; privacy review required; ~1–2 days.
6. **Summary** — LLM/local summariser; adds risk and privacy surface; drop unless everything else
   is done.
7. **Batch ZIP download** — convenience; ~0.5 day.

---

## 9. Report specification

### 9.1 Naming and identity

- PDF: `{sanitised_stem}_transcript.pdf`
- TXT: `{sanitised_stem}_transcript.txt`
- JSON (internal/optional): `{sanitised_stem}_transcript.json`
- Report ID: `VTT-{YYYYMMDD}-{6 uppercase hex}` (e.g. `VTT-20261207-7F3A2C`), generated once per
  report and printed on every page.
- The input SHA-256, pipeline version, model and settings are printed in "Processing details".

### 9.2 PDF layout (A4, neutral professional)

```
┌─────────────────────────────────────────────────────────────┐
│ [Logo]  Transcript Report                    Report ID      │
│         Voice-to-Text Agent                  VTT-...        │
├─────────────────────────────────────────────────────────────┤
│ Summary                                                     │
│ File: support_call_ta.mp3     Duration: 00:12:34            │
│ Date: 2026-11-20 (file metadata)   Processed: 2026-12-07    │
│ Language: Tamil (ta)  Confidence: 96%  Mixed: No            │
│ Speakers: not available   Overall ASR confidence: 84%       │
│ Low-confidence segments: 3   Engine: whisper-tamil-medium   │
├─────────────────────────────────────────────────────────────┤
│ Transcript                                                  │
│ 00:00:00                                                    │
│ வணக்கம், நலமா?                                              │
│                                                             │
│ 00:00:03                                                    │
│ நலம், நன்றி. █████ (amber highlight = low confidence)       │
│ ...                                                         │
├─────────────────────────────────────────────────────────────┤
│ Quality notes                                               │
│ • 00:04:12–00:04:19 low ASR confidence (possible noise).    │
│ • Tamil accuracy is best-effort; review flagged passages.   │
│ • Speaker labels unavailable (diarization disabled).        │
├─────────────────────────────────────────────────────────────┤
│ Processing details                                          │
│ Pipeline 0.1.0 · whisper-tamil-medium · CPU int8            │
│ VAD Silero · region timestamps · RTF 0.62                   │
│ Input SHA-256 ... · Cost: local compute only                │
├─────────────────────────────────────────────────────────────┤
│ Confidential — contains personal data        Page X of Y    │
└─────────────────────────────────────────────────────────────┘
```

**Formatting rules**
- Timestamps `HH:MM:SS` in PDF; `HH:MM:SS.mmm` in TXT and JSON.
- Tamil, Devanagari, Arabic and Mandarin use bundled/system font fallbacks (Noto Sans Tamil,
  Noto Sans Devanagari, Noto Sans Arabic, Noto Sans CJK SC, Nirmala UI); test extraction after
  rendering.
- Arabic (and any RTL script) paragraphs use `dir="auto"` / `unicode-bidi: plaintext`; do not
  reverse text manually.
- Low confidence: amber background + `⚠` marker in PDF; `[LOW CONFIDENCE]` prefix in TXT.
- Speaker turns are grouped when labels exist, share a speaker, and are < 2 s apart.
- Page footer: report ID, "Confidential — contains personal data", page X of Y.
- No audio is embedded in the report.

### 9.3 TXT format

```
VOICE-TO-TEXT TRANSCRIPT
Report ID: VTT-20261207-7F3A2C
File: support_call_ta.mp3
Duration: 00:12:34
Date: 2026-11-20 (file metadata)
Processed: 2026-12-07T10:15:00Z
Language: Tamil (ta) | Confidence: 96% | Mixed: No
Speakers: not available | Overall confidence: 84% (Medium) | Low-confidence segments: 3
Engine: faster-whisper whisper-tamil-medium (CPU int8)
Input SHA-256: ...

TRANSCRIPT
[00:00:00.000 - 00:00:03.420] வணக்கம், நலமா?
[00:00:03.420 - 00:00:07.880] நலம், நன்றி.
[LOW CONFIDENCE] [00:04:12.100 - 00:04:19.300] ...

QUALITY NOTES
- 00:04:12–00:04:19 low ASR confidence (possible noise).
- Tamil accuracy is best-effort; review flagged passages.
- Speaker labels unavailable (diarization disabled).

PROCESSING DETAILS
Pipeline: 0.1.0
Model: whisper-tamil-medium | Compute: int8 | Device: cpu
VAD: Silero | Timestamp mode: VAD region | Overlap: 0.5 s
RTF: 0.62 | Processing time: 00:07:48
Cost: local compute only (USD 0.0002)
```

Encoding: UTF-8 without BOM, `\n` line endings (Windows editors handle it; document this).

---

## 10. Batch queue and reliability

- **State machine:** `queued → decoding → transcribing → diarizing → reporting → done`
  with `failed`/`cancelled` reachable from any stage.
- **Isolation:** each file runs in its own try/except; `KeyboardInterrupt`/`SystemExit` are not
  swallowed. A failed stage records `stage`, `error_type`, message and traceback; the worker moves
  to the next file.
- **Crash recovery:** files left in an active state on startup are marked `failed` with
  "interrupted"; `vtt batch --resume JOB_ID` retries only non-done files.
- **Hard crashes/OOM:** document that the OS may kill the process; the resume path recovers.
  Optionally run the batch worker under a small supervisor script that restarts once.
- **Progress:** per-file percent = chunks transcribed / total chunks; job percent = weighted by
  audio duration (not file count), so a 1-hour file does not jump from 0 to 50%.
- **Error log:** `errors.csv` (Excel-friendly, UTF-8 with BOM for Excel) and `errors.json`;
  columns: file, stage, error_type, message, timestamp. Never include transcript text in logs.
- **Summary:** counts, total audio minutes, total processing minutes, RTF, success rate,
  estimated cost, slowest file.
- **Cancellation:** UI/CLI sets a flag; the worker checks between chunks and between files, marks
  the current file `cancelled`, and stops.
- **Concurrency:** default 1 worker with a router that caches up to 4 int8 models. `--workers 2`
  allowed for short files; document the RAM/CPU trade-off. SQLite writes are serialized.
- **Retry policy:** one retry for transient decode/IO errors; no retry for unsupported/corrupt
  files. OOM retry with `beam_size=1` only if explicitly enabled.
- **Exit codes:** `0` all succeeded; `2` partial success; `1` job-level failure (e.g., output dir
  unwritable). Documented in `--help`.

---

## 11. Privacy and security

**Design defaults**
- **The local engine is the main engine for every language.** No telemetry; no runtime network
  calls except the explicit, opt-in cloud backstop. Model downloads only during setup, from pinned
  Hugging Face revisions.
- Cloud is an **opt-in backup for the eligibility list (§2.5) only** and is **off** in config; enabling
  requires `--allow-cloud` (CLI) or an explicit UI checkbox plus an environment flag. Each cloud
  job records provider/model/minutes in the report and DB. Never fall back silently.
- Uploaded audio is stored under `data/` with UUID names; original names only in metadata.
- `data/`, `.env`, model caches and eval audio are gitignored.
- Report files contain personal data by nature: mark them "Confidential", bind the UI to
  `127.0.0.1` by default, and document access control.

**Access and deletion**
- `vtt delete --file ID | --job ID | --older-than 30d [--yes]` removes DB rows, uploads, work
  audio, reports and logs. Best-effort overwrite before delete; document that SSD wear-levelling
  makes secure erase imperfect.
- Retention config: `retention_days: 30`, `delete_audio_after_report: true` (default). Reports are
  kept unless explicitly deleted.
- Optional UI password via env (`VTT_UI_PASSWORD`); never expose Gradio publicly by default.

**Cloud rules (backup only, opt-in, eligibility list §2.5)**
- The local engine is the **main engine for every language**. Cloud is an **opt-in backup** used
  only for languages on the confirmed eligibility list and only when the user explicitly opts in
  per job. Requests for ineligible languages are refused.
- Written confirmation that the vendor does not train on the audio; record the terms/date in
  `docs/PRIVACY.md`.
- No automatic fallback; the report marks a language `cloud_backstop_eligible` and the user sees
  which files will leave the machine before confirming.
- Strip metadata where possible; send only the audio chunks needed; log request counts and cost.
- For Tamil/Tanglish, prefer Sarvam Saaras v4 `codemix`; for a generic backup, `gpt-transcribe`
  (not deprecated `whisper-1`). Verify timestamp support; chunk at VAD boundaries and use region
  times if the provider does not return word timestamps.
- Send only the minimum audio; record provider, model, minutes and cost per job.
- **Cloud never replaces local silently** — the report always states which engine produced the
  text and why the backstop was used.

**Model/licence hygiene**
- Whisper: MIT/Apache-2.0 (check the exact checkpoint card).
- IndicWhisper: MIT (code and fine-tuned weights, per AI4Bharat); verify the downloaded checkpoint.
- `vasista22/whisper-*` fine-tunes: check each model card and record attribution.
- Qwen3-ASR is not used (no Tamil support); do not ship it.
- pyannote `community-1`: MIT code, CC-BY-4.0 weights; attribution in README (only if used).
- Silero VAD: MIT.
- Fonts: Noto OFL; Playwright/Chromium BSD-style; document in `THIRD_PARTY_NOTICES.md`.
- Pin model revisions and record them in reports.

---

## 12. Accuracy and evaluation plan

### 12.1 Test set

- **Priority languages:** English, Tamil, Hindi. **Extended:** Spanish, French, German, Portuguese,
  Italian, Arabic, Mandarin. **Mixed:** en–ta and en–hi. (10 languages + 2 mixed.)
- **Per language:** at least 3 recordings, 30 s–3 min:
  1. clear read speech (FLEURS or similar),
  2. conversational/interview style (consented team recording),
  3. noisy/telephone-style clip for at least one recording per language.
- **Priority languages get heavier coverage** (more recordings, human-checked references). The
  extended seven need at least one clean reference each to report honest WER/CER and to decide
  whether the language is "cloud-backstop eligible".
- **Sources:**
  - FLEURS — `en_us`, `ta_in`, `hi_in` (priority) and `es_419`, `fr_fr`, `de_de`, `pt_br`,
    `it_it`, `ar_eg`, `cmn_hans_cn` (extended) for reproducible read-speech references — eval only.
  - IndicVoices/Kathbath (if accessible) for conversational Indic speech.
  - Team-recorded, consented clips for names, numbers, accents and code-switching.
- **References:** human-checked; store in `eval/references/{id}.txt`; manifest records language,
  speakers, condition, duration, licence/consent.
- **Mixed-language references:** one en–ta and one en–hi recording, 1–3 min, with deliberate
  mid-sentence switches. Score overall; also score the pure-language spans if practical.
- **PRD "10 languages" measure:** met by covering all 10 languages + 2 mixed cases. Priority
  languages are held to accuracy targets; extended languages are supported locally with
  measured-and-reported accuracy (and cloud-backstop eligibility if above target).

### 12.2 Metrics

- **WER** for en/ta/hi/es/fr/de/pt/it/ar; **CER** as a secondary metric for Tamil, Hindi, Arabic
  and Mandarin (script/agglutination can inflate WER), and as the primary metric for Mandarin.
- **Normalisation (script-safe):** Unicode NFC, remove punctuation, collapse whitespace, lowercase
  Latin only. **Do not strip Devanagari matras/nuktas, Tamil combining marks, or Arabic diacritics**
  — the default Whisper normaliser does this and inflates Indic/Arabic WER. Use a documented custom
  normaliser.
- **LID accuracy:** top-1 correct / total; confusion matrix across the 10 languages + mixed.
- **Report success:** PDF+TXT present and non-empty / attempted.
- **Batch resilience:** number of batches stopped by a bad file (target 0).
- **RTF** = processing seconds / audio seconds; **cost/min** = (compute $ + cloud $) / audio min.
- **Diarization (optional):** spot-check speaker attribution; DER only if reference RTTMs exist —
  otherwise report qualitative accuracy and label it as such.

### 12.3 Harness

```bash
vtt eval --manifest eval/manifest.jsonl \
         --models en:large-v3-turbo,ta:whisper-tamil-medium,hi:indicwhisper-hi,base:large-v3 \
         --out results/2026-12-06 \
         --diarize false
```

Outputs:
- `results/{date}/per_file.csv` — id, language, WER/CER, LID correct, RTF, cost.
- `results/{date}/per_language.csv` — aggregate.
- `results/{date}/summary.md` — table + pass/fail vs targets.
- `docs/ACCURACY.md` — curated results, methodology, caveats, date, model revisions.

### 12.4 Decision gate — Sun 6 Dec (moved from 4 Dec)

Choose the models using measured data, not vendor claims:

| Criterion | Weight | Notes |
|---|---|---|
| WER/CER on our 10+2 set | 40% | English ≤ 10%, Hindi ≤ 15%; Tamil ≤ 15% via the cloud backstop (local best-effort reported); extended languages measured and reported. |
| LID accuracy | 15% | ≥ 95% across the 10 languages + mixed. |
| CPU RTF on demo machine | 20% | 1 h ≤ 45 min (stretch 30 min). |
| Timestamp/confidence quality | 10% | Region timestamps acceptable for Indic models. |
| Install/ops complexity | 10% | Must be reproducible from the README. |
| Cost | 5% | Local vs cloud per minute. |

Candidates by language:
- **English:** `large-v3-turbo` vs `large-v3` (accuracy reference).
- **Hindi:** IndicWhisper-Hindi (medium) vs `vasista22/whisper-hindi-*` vs `large-v3-turbo`.
- **Tamil:** `vasista22/whisper-tamil-medium` vs `whisper-tamil-small` vs IndicWhisper-Tamil vs
  `lemuralabs/tamil-asr-qwen3` (no timestamps; only if accuracy gap is decisive).
- **Extended (es/fr/de/pt/it/ar/zh):** base `large-v3` vs `large-v3-turbo` (speed/accuracy).
- **Mixed en–hi:** `Whisper-Hinglish-preview` (licence check) vs `large-v3`.
- **Cloud backstop:** local best-effort vs Sarvam Saaras v4 `codemix` (opt-in only) for the
  eligibility list — Tamil, en–ta, hi, en–hi, and the 10 most-used languages. Tamil uses the
  backstop to reach the 15% WER target.

**Cost reporting:** local marginal cost is effectively hardware/electricity; report measured
processing time and a configurable $/hour, plus cloud list prices for comparison. Examples:
Sarvam Saaras v4 ~₹0.49/min (~$0.006/min); OpenAI `gpt-transcribe` $0.0045/min. Verify at
submission; never present an estimate as a bill.

---

## 13. Testing and QA

### 13.1 Unit tests
- Extension allowlist, probe failures, duration parsing, SHA-256.
- Chunk planner: regions < 28 s, > 28 s, no speech, leading/trailing silence, overlap math.
- Router: priority + extended language + mixed selection; cloud-backstop eligibility flag; fallback to turbo on model-load failure.
- Merge: duplicate prefix removal, monotonic timestamps, Tamil/Hindi spaced joining.
- Timestamp mode: word timestamps for base Whisper, VAD region times for Indic fine-tunes.
- Confidence thresholds and flag assignment.
- Safe filenames, report ID format, atomic write, retention/deletion.
- TXT rendering snapshots; HTML template rendering with Unicode.

### 13.2 Integration tests
- Each format (mp3/wav/m4a/mp4/ogg/flac) → report exists, non-empty, contains report ID.
- Batch with one corrupt, one unsupported, one valid → valid succeeds, errors logged.
- Kill/resume: mark a file processing, restart, `--resume` finishes it.
- Diarization unavailable (no token) → success with `speakers_unavailable`.
- No-speech file → valid report, no hallucinated text.
- 1-hour synthetic file (concatenated speech/silence) → RTF and memory recorded.
- Tamil/Devanagari/Arabic/Mandarin PDF → `pdftotext` extraction contains expected script; no tofu boxes; Arabic renders RTL.

### 13.3 End-to-end demo test
- Scripted run of `docs/DEMO_SCRIPT.md` on a clean checkout: setup → transcribe 3 files →
  batch with a bad file → open reports. Must pass on 10 Dec.

### 13.4 Quality gates
- `pytest -q` green; `ruff check` clean; optional `mypy` on core modules.
- No secrets or audio in git; `git status` clean of `data/`.
- Fresh-venv install test on the demo machine (README steps only).
- Report field checklist verified against PRD §4 for 3 sample files.

### 13.5 Performance measurements to record
- Model load time, decode time, VAD time, ASR time, diarization time, PDF time.
- RTF per model/language; peak RAM (psutil); 1-hour file wall time.
- These numbers go into reports (processing details) and `docs/ACCURACY.md`.

---

## 14. Timeline and milestones

The PRD's 17-day plan is no longer realistic: the stakeholder is **unavailable 1–5 Dec**, leaving
**11 working days** (26–30 Nov and 6–11 Dec). The plan therefore front-loads the core and reports
before the break and treats diarization as a stretch item.

| Date | Focus | Output / done when | Gate |
|---|---|---|---|
| **Thu 26 Nov** | Plan rev3; environment; model setup | Repo skeleton; `vtt doctor`; PyAV decode; download + convert Tamil/Hindi/turbo models; 5-min RTF for en/ta/hi + base | **G1: scope + Tamil target direction agreed** |
| **Fri 27 Nov** | Decisions; test set; PDF spike | Tamil target + cloud-backstop policy signed; manifest (10 languages + 2 mixed, priority first) and references for priority languages; LID + router + single-file → JSON/TXT; Tamil/Devanagari/Arabic PDF spike | Decisions locked |
| **Sat 28 Nov** | Reports + long files | PDF+TXT report for en/ta/hi; region-aware chunking/merge on a 10-min file; confidence flags | First real reports |
| **Sun 29 Nov** | Batch + accuracy v1 | Batch skeleton with per-file errors; `vtt eval` runs; first WER/CER/LID table for priority 3 + 2 mixed, extended languages sampled | Accuracy harness works |
| **Mon 30 Nov** | **Mid-point candidate freeze** | End-to-end CLI (single + batch), PDF/TXT, initial accuracy, known-issues list; tag `midpoint-candidate`; handover notes | **G2: runnable candidate** |
| **Tue 1 – Sat 5 Dec** | **UNAVAILABLE** | No work; repo left in a runnable state; no background jobs | — |
| **Sat 5 Dec (eve) / Sun 6 Dec** | Catch-up + mid-point pack | Full eval; fix blockers only; accuracy table, risks, demo script, slides; rehearse | **G3: review pack ready** |
| **Mon 7 Dec** | **MID-POINT REVIEW** | Show progress, accuracy, risks; collect feedback; lock Must scope | **G4: feedback + scope lock** |
| **Tue 8 Dec** | Batch/confidence/hardening | Queue progress + resume + error log; confidence flags; mixed handling; cloud backstop adapter (eligibility list §2.5 only); docs | F5/F6 complete |
| **Wed 9 Dec** | Final accuracy + regression | Final eval; long-file/format tests; UI polish; all Must complete; diarization only if everything is green | **G5: all Must complete** |
| **Thu 10 Dec** | **FREEZE** | No new features; README, user guide, privacy, demo rehearsal, packaging | **G6: release candidate** |
| **Fri 11 Dec** | **FINAL SUBMISSION** | Submit code, reports, docs, demo/presentation | Submitted |

**Handover state for 1–5 Dec (must be true by 30 Nov EOD):**

- `README.md` quickstart works from a fresh venv on this laptop.
- `vtt transcribe` and `vtt batch` run on the sample files; no background jobs left running.
- `docs/STATUS.md` lists what works, what is broken, and the next three tasks.
- `eval/manifest.jsonl` + references are committed (audio gitignored; paths documented).
- Sample reports for en/ta/hi exist under `reports/samples/`.
- Git tag `midpoint-candidate`; no uncommitted work that only exists in memory.

**Daily rhythm:** 15-minute stand-up; update `docs/DECISIONS.md` and risk status; end-of-day demo
of the current vertical slice; if a Must item slips > 1 day, cut the lowest-priority Should item
(diarization first) and record the decision.

**Effort estimate (one developer):** ~9.5 focused dev-days across 11 working days. The Must scope
is feasible only if (a) the Tamil/Hindi model conversion works by 27 Nov, (b) the PDF spike
succeeds by 27 Nov, and (c) diarization is dropped or treated as a demo-only extra. With two
people, split ASR/eval and reporting/batch; the critical path is still the 30 Nov candidate.

---

## 15. Risks and mitigations

| # | Risk | Prob. | Impact | Mitigation | Trigger / decision |
|---|---|---|---|---|---|
| 1 | CPU-only ASR too slow (especially Tamil/Hindi medium) | High | High | Benchmark all local paths day 1; int8 + 16 threads; Tamil-small/Hindi-medium fallback; Arc/OpenVINO spike only if needed | RTF > 0.75 on 5-min sample → switch to smaller variant by 28 Nov |
| 2 | Tamil accuracy misses 15% WER target | **High** | High | Use Tamil fine-tune (not base Whisper) locally; **meet 15% WER via the opt-in cloud backstop** (Sarvam); report local WER/CER and label local as best-effort | Local Tamil WER > 30% → rely on the backstop and flag clearly |
| 3 | Tamil/Hindi fine-tune conversion or timestamp issues | High | High | Convert to CT2 by 27 Nov; use VAD region timestamps, not timestamp tokens; fall back to transformers pipeline if conversion fails | Conversion fails by 28 Nov → use transformers backend for ta/hi |
| 4 | Diarization install/token/CPU cost | High | Low | Feature-flagged; graceful "not available"; **defer** unless all Must is green by 8 Dec | Not started by 8 Dec → ship without labels |
| 5 | PDF complex-script rendering (Tamil, Devanagari, **Arabic RTL**, Mandarin) | Medium | High | Spike 27 Nov with Playwright; test `pdftotext`; bundle Noto Sans Tamil/Devanagari/Arabic/CJK | Broken shaping or RTL → switch renderer/fonts by 29 Nov |
| 6 | Mixed-language quality (en–ta especially) | High | Medium | Per-region LID; flag mixed; best-effort wording; **opt-in cloud backstop** for en–ta | en–ta WER > 35% → mark best-effort + offer cloud backstop |
| 7 | Extended-language accuracy below target (es/fr/de/pt/it/ar/zh) | Medium | Medium | Base local model; report measured WER/CER honestly; the backstop is available for these languages | Any extended language > its target → offer the opt-in backstop, keep local default |
| 8 | No reference transcripts / eval effort now spans 10 languages | **High** | Medium | FLEURS for all 10 + 2 consented mixed clips; human-check a sample; priority languages get more references than extended | Only priority references ready by 27 Nov → extended languages use FLEURS only |
| 9 | Lost 5 days (1–5 Dec) | **Certain** | High | Front-load core + reports by 30 Nov; handover notes; 5–6 Dec catch-up; cut diarization/nice-to-haves | 30 Nov candidate not runnable → cut scope immediately |
| 10 | Scope creep / nice-to-haves | High | High | Scope lock 7 Dec; Must-first; explicit cut list; extended languages use the base model (no per-language tuning) | Any Must at risk → cut translation/summary/Word/UI polish |
| 11 | Batch crash or OOM kills the process | Medium | Medium | Per-file isolation, resume, bounded workers, disk checks | Crash in test → add resume test and reduce workers |
| 12 | Privacy incident / accidental upload | Low | High | Local default, explicit opt-in, `.gitignore`, no telemetry, deletion command; backstop never automatic | Any cloud code path without consent → block release |
| 13 | Windows path/Unicode/filename issues | Low | Medium | `pathlib`, sanitisation, Unicode tests, atomic writes | Report write failure on Unicode name → fix before 28 Nov |
| 14 | No ffmpeg on PATH / exotic codec | Low | Low | PyAV bundled; imageio-ffmpeg fallback; reject unsupported with clear error | Decode failure → fallback decoder |
| 15 | Model licensing/availability (Hinglish preview, IndicWhisper) | Medium | Medium | Verify licence before shipping; prefer MIT/Apache checkpoints; record attribution | Licence unclear → use base Whisper/turbo and flag lower accuracy |

---

## 16. Decisions and remaining sign-offs

| # | Decision | Status / default | Needed by |
|---|---|---|---|
| 1 | Languages | **Decided (rev 3):** 10 languages — en, ta, hi, es, fr, de, pt, it, ar, zh — plus mixed en–ta, en–hi. En/ta/hi are priority (dedicated models). | Done 26 Nov |
| 2 | Main vs backup engine | **Decided:** local is the **main engine for every language**; cloud is an **opt-in backup for the eligibility list (§2.5)** | Done 26 Nov |
| 3 | Cloud budget | **Default:** $0 core; $50 cap if approved, tracked per call | Done 26 Nov |
| 4 | Speaker labels | **Explained:** anonymous labels only, no names; optional/deferred | No action now |
| 5 | Report branding | **Decided:** neutral A4 template; org name/logo placeholders | Done 26 Nov |
| 6 | Demo machine | **Decided:** this laptop (CPU-only) | Done 26 Nov |
| 7 | Retention | **Default:** 30 days; delete work audio after report; manual delete command | 27 Nov |
| 8 | Eval corpus | **Default:** FLEURS for all 10 languages + consented mixed recordings; priority languages get more references | 27 Nov |
| 9 | **Tamil accuracy target** | **Decided:** 15% WER is met via the **cloud backstop**; local is best-effort and flagged | Done 26 Nov |
| 10 | **Backstop-eligible list** | **Decided:** Tamil, en–ta, Hindi, en–hi, plus the 10 most-used world languages (en, zh, hi, es, fr, ar, bn, pt, ru, ur) | Done 26 Nov |
| 11 | Extended-language model | **Default:** base `large-v3`/turbo for es/fr/de/pt/it/ar/zh; no per-language fine-tunes this cycle | 27 Nov |
| 12 | Hinglish-preview licence | Verify before shipping; if unclear, use base Whisper for en–hi | 28 Nov |
| 13 | Cloud vendor/no-training terms | Required only if the backstop is used; record in `docs/PRIVACY.md` | 6 Dec |

---

## 17. Deliverables and definition of done

### 17.1 Required deliverables (PRD §8)

- [ ] Working agent, demo-ready, with sample reports (one per test recording).
- [ ] Market analysis (`docs/MARKET_ANALYSIS.md`).
- [ ] Accuracy results across languages (`docs/ACCURACY.md`).
- [ ] Source code, setup instructions, `README.md`, `docs/USER_GUIDE.md`.
- [ ] Final demo/presentation (`docs/DEMO_SCRIPT.md` + slides).

### 17.2 Definition of done — Must features

- [ ] All six input formats work; long files split/joined with monotonic timestamps and no
      duplicated words at seams.
- [ ] LID ≥ 95% across the 10 languages + mixed; transcript in the original language/script.
- [ ] English WER ≤ 10%; Hindi ≤ 15%; Tamil ≤ 15% **via the cloud backstop** (local best-effort reported).
- [ ] Extended languages (es/fr/de/pt/it/ar/zh) are transcribed locally and their measured WER/CER
      is reported; higher accuracy is available via the opt-in backstop.
- [ ] Mixed en–ta / en–hi files are flagged best-effort and reported separately.
- [ ] Cloud backstop is off by default, opt-in per job, allowed only for the eligibility list,
      and logged with provider/model/minutes/cost.
- [ ] One PDF + one TXT per recording, exact naming, all PRD metadata fields.
- [ ] Low-confidence segments marked in both formats; file-level confidence shown.
- [ ] Batch queue with progress and error log; corrupt file does not stop the batch.
- [ ] No crashes on empty/silent/no-audio files; each produces a clear outcome.
- [ ] Fresh-venv setup from README works on the demo machine.
- [ ] Privacy notes and deletion command documented and tested.
- [ ] Sample reports covering the priority languages, both mixed cases, and at least one extended
      language in the submission bundle.

### 17.3 Should-feature completion criteria

- [ ] Batch resume after a kill; summary matches DB.
- [ ] Confidence flags and quality notes verified on noisy and mixed-language files.
- [ ] **Stretch:** speaker labels on at least one 2-speaker file, or a documented graceful
      fallback. Not a release blocker; likely deferred due to the 1–5 Dec absence.

---

## 18. Demo plan (5–7 minutes)

1. **Problem (30 s):** manual transcription is slow, English-centric, and privacy-sensitive.
2. **Live single file (2 min):** upload a Tamil (or Hindi) clip; show detected language,
   timestamps, confidence, and the generated PDF/TXT with correct script rendering.
3. **Batch + resilience (1.5 min):** queue 4 files including a corrupt one; show progress, the
   error log, and that the other 3 finish.
4. **Mixed language + labels (1 min):** open an en–ta or en–hi report; point out the mixed-language
   flag and best-effort note. If diarization was implemented, show speaker labels; otherwise
   explain that it is a Should feature deferred by scope.
5. **Accuracy + cost (1 min):** show the per-language WER/CER table for the 10 languages, LID
   accuracy, RTF, and cost/minute vs the cloud list price. Point out which languages are marked
   `cloud_backstop_eligible`.
6. **Local-first + privacy (30 s):** local is the main engine for every language; cloud is an
   opt-in backup for the eligibility list (Tamil, en–ta, hi, en–hi, 10 most-used); no training on
   audio; deletion command.
7. **Close (30 s):** Must features done; 10 languages + 2 mixed supported; next steps.

Backup: pre-generated reports and a recorded screen capture in case the live demo machine is slow.

---

## 19. Immediate next 48 hours (actionable checklist)

**Thu 26 Nov (today)** — decisions confirmed
- [x] **Tamil target:** use the **cloud backstop** for higher accuracy (PRD 15% WER); local is
      best-effort and flagged.
- [x] **Backstop-eligible list:** Tamil, en–ta, Hindi, en–hi, plus the 10 most-used world languages.
- [ ] `git init`; repo skeleton, `pyproject.toml`, `.gitignore`, `config/default.yaml`.
- [ ] Create venv; install `faster-whisper`, `av`, `pydantic-settings`, `typer`, `rich`, `jinja2`,
      `playwright`, `gradio`, `jiwer`, `rapidfuzz`, `pytest`, `ruff`, `psutil`.
- [ ] Implement `vtt doctor`: Python, CPU/RAM, PyAV, model cache, fonts, disk, optional HF token.
- [ ] Download `large-v3-turbo`, Tamil-medium/small, Hindi-medium, base `large-v3`; convert to
      CTranslate2 int8; transcribe a 2-minute sample in each; record load time, RTF and RAM.
- [ ] Spike PDF rendering with Tamil + Devanagari + Arabic (RTL) text via Playwright; verify
      `pdftotext`.

**Fri 27 Nov**
- [ ] Record decisions in `docs/DECISIONS.md` (10 languages, priority vs extended, cloud-backstop
      policy, Tamil target).
- [ ] Record/collect test clips: priority en/ta/hi + one en–ta and one en–hi mixed + at least one
      extended-language clip (FLEURS); write references; start `eval/manifest.jsonl`.
- [ ] Build ingest + decode + VAD regions + LID + router + single-file → JSON/TXT.
- [ ] PDF + TXT report for at least one Tamil and one Hindi file.
- [ ] Gate G1: scope, languages (10+2), cloud-backstop policy, Tamil target, branding, retention signed off.

**Sat 28 – Sun 29 Nov**
- [ ] Reports for the priority languages; region-aware long-file handling; seam check.
- [ ] Batch skeleton with per-file error isolation; confidence flags.
- [ ] `vtt eval` runs; first WER/CER/LID table for priority 3 + 2 mixed, extended sampled.
- [ ] If RTF > 0.75, switch to Tamil-small / Hindi-medium or start the Arc spike.

**Mon 30 Nov (must be done before the break)**
- [ ] Freeze `midpoint-candidate`: CLI single + batch, PDF/TXT, initial accuracy, known issues.
- [ ] Write `docs/STATUS.md`, sample reports under `reports/samples/`, and handover notes.
- [ ] Commit, tag, stop all background jobs. No work 1–5 Dec.

**Sat 5 Dec (evening) – Sun 6 Dec**
- [ ] Re-run full eval; fix blockers only; build the mid-point pack (accuracy, risks, demo, slides).
- [ ] Rehearse the 7 Dec demo; verify the candidate still runs after the break.

---

## 20. Appendix — key commands and config

### 20.1 CLI surface

```bash
vtt doctor
vtt models download base ta hi     # base covers the extended languages
vtt models convert ta hi           # HF Whisper → CTranslate2 int8
vtt transcribe input.mp3 --out reports/ [--language es] [--allow-cloud]
vtt batch recordings/ --recursive --out reports/ --workers 1 --resume
vtt report FILE_ID --formats pdf,txt
vtt eval --manifest eval/manifest.jsonl \
         --models en:large-v3-turbo,ta:whisper-tamil-medium,hi:indicwhisper-hi,base:large-v3 \
         --out results/
vtt delete --older-than 30d --yes
vtt ui            # launches Gradio on 127.0.0.1:7860
```

### 20.2 `config/default.yaml`

```yaml
app:
  data_dir: ./data
  output_dir: ./reports
  retention_days: 30
  delete_audio_after_report: true
  bind: 127.0.0.1
  ui_password_env: VTT_UI_PASSWORD

asr:
  backend: faster-whisper
  device: cpu
  compute_type: int8
  cpu_threads: 16
  beam_size: 5
  temperature: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
  condition_on_previous_text: false
  models:
    en: large-v3-turbo
    ta: vasista22/whisper-tamil-medium
    ta_fallback: vasista22/whisper-tamil-small
    hi: indicwhisper-hi-medium
    base: large-v3                    # extended languages: es, fr, de, pt, it, ar, zh
    en_hi: whisper-hinglish-preview   # licence check; else large-v3
  timestamp_mode:
    en: word
    ta: vad_region
    hi: vad_region
    base: word
    en_hi: word

languages:
  priority: [en, ta, hi]
  extended: [es, fr, de, pt, it, ar, zh]
  mixed: [en+ta, en+hi]
  cloud_backstop_eligible: [ta, en+ta, hi, en+hi,   # Tamil, en-ta, Hindi, en-hi
                            en, zh, hi, es, fr, ar, bn, pt, ru, ur]  # 10 most-used languages

chunking:
  max_seconds: 28
  overlap_seconds: 0.5
  vad:
    min_silence_ms: 500
    min_speech_ms: 250
    speech_pad_ms: 200

lid:
  strategy: whisper-aggregate
  fallback: glotlid
  min_confidence: 0.60
  mixed_threshold: 0.30

diarization:
  enabled: false
  backend: pyannote-community-1
  hf_token_env: HF_TOKEN

confidence:
  low_word_prob: 0.35
  low_avg_logprob: -1.0
  high_no_speech_prob: 0.60
  high_compression_ratio: 2.4
  low_segment_word_ratio: 0.20

report:
  formats: [pdf, txt]
  org_name: "Voice-to-Text Agent"
  logo: null
  include_json: false

cloud:
  enabled: false                      # local is the main engine for every language
  role: backstop                      # opt-in backup, eligibility list only
  only_if_eligible_language: true     # uses languages.cloud_backstop_eligible
  provider: sarvam
  model: saaras:v4
  mode: codemix
  price_per_minute_usd: 0.006
  fallback_provider: openai
  fallback_model: gpt-transcribe
  fallback_price_per_minute_usd: 0.0045

cost:
  local_gpu_hourly_usd: 0.0
  local_cpu_hourly_usd: 0.0
  electricity_usd_per_kwh: 0.15
```

### 20.3 Evaluation manifest (JSONL)

```json
{"id":"en_01","path":"eval/audio/en_01.wav","language":"en","reference":"eval/references/en_01.txt","condition":"clear","speakers":1,"duration_s":95,"license":"consented"}
{"id":"ta_01","path":"eval/audio/ta_01.wav","language":"ta","reference":"eval/references/ta_01.txt","condition":"clear","speakers":1,"duration_s":120,"license":"consented"}
{"id":"hi_01","path":"eval/audio/hi_01.wav","language":"hi","reference":"eval/references/hi_01.txt","condition":"clear","speakers":1,"duration_s":110,"license":"consented"}
{"id":"es_01","path":"eval/audio/es_01.wav","language":"es","reference":"eval/references/es_01.txt","condition":"clear","speakers":1,"duration_s":100,"license":"cc-by-fleurs"}
{"id":"fr_01","path":"eval/audio/fr_01.wav","language":"fr","reference":"eval/references/fr_01.txt","condition":"clear","speakers":1,"duration_s":100,"license":"cc-by-fleurs"}
{"id":"de_01","path":"eval/audio/de_01.wav","language":"de","reference":"eval/references/de_01.txt","condition":"clear","speakers":1,"duration_s":100,"license":"cc-by-fleurs"}
{"id":"pt_01","path":"eval/audio/pt_01.wav","language":"pt","reference":"eval/references/pt_01.txt","condition":"clear","speakers":1,"duration_s":100,"license":"cc-by-fleurs"}
{"id":"it_01","path":"eval/audio/it_01.wav","language":"it","reference":"eval/references/it_01.txt","condition":"clear","speakers":1,"duration_s":100,"license":"cc-by-fleurs"}
{"id":"ar_01","path":"eval/audio/ar_01.wav","language":"ar","reference":"eval/references/ar_01.txt","condition":"clear","speakers":1,"duration_s":100,"license":"cc-by-fleurs"}
{"id":"zh_01","path":"eval/audio/zh_01.wav","language":"zh","reference":"eval/references/zh_01.txt","condition":"clear","speakers":1,"duration_s":100,"license":"cc-by-fleurs"}
{"id":"mixed_enta_01","path":"eval/audio/mixed_enta_01.wav","language":"ta","languages":["ta","en"],"reference":"eval/references/mixed_enta_01.txt","condition":"code-switch","speakers":2,"duration_s":150,"license":"consented"}
{"id":"mixed_enhi_01","path":"eval/audio/mixed_enhi_01.wav","language":"hi","languages":["hi","en"],"reference":"eval/references/mixed_enhi_01.txt","condition":"code-switch","speakers":2,"duration_s":150,"license":"consented"}
```

---

**Bottom line:** the plan is feasible only if (1) Tamil/Hindi model conversion and the CPU RTF
benchmark pass by **27 Nov**, (2) the Tamil/Devanagari/Arabic PDF spike passes by **27 Nov**, and
(3) the **30 Nov** candidate is runnable before the break. Scope is now decided: **10 languages +
2 mixed**, local as the main engine, and an **opt-in cloud backstop** (Sarvam / OpenAI) for the
confirmed eligibility list — Tamil, en–ta, hi, en–hi, and the 10 most-used languages. Tamil's 15%
WER target is met via the backstop; local Tamil is best-effort and flagged. The Must path does not
depend on the backstop or on diarization. The 1–5 Dec absence is the biggest schedule risk —
protect the 30 Nov freeze above all else.
