# Decisions (ADR log)

One entry per significant choice. Keep it short.

## 2026-12-09 — Cloud backstop: per unit, all-or-nothing, mode by mixedness

Sarvam's REST endpoint accepts at most 30 s, so the backstop sends one speech unit per request and
adopts the returned segments with the unit's offset. A failed unit abandons the provider wholesale:
a silent hole is worse than keeping the lower-accuracy local text. Pure Tamil/Hindi calls use
`transcribe` mode; `codemix` is only for en–ta / en–hi. Measured on one Tamil call, `transcribe`
gave CER 9.1% against `codemix` 24.5% on the same audio. Secrets come from a gitignored project-root
`.env`, loaded automatically; a real shell variable wins over the file.

## 2026-11-27 — Evaluation focus: customer-care calls

The customer is a customer-care company, so the primary eval set is agent/customer calls in
English, Tamil, Hindi, Tanglish and Hinglish, degraded to 8 kHz telephony, with order IDs and
phone numbers scored by entity recall. Extended-language test data was removed; those languages
stay supported by the product but are not part of the current test focus.

Consequence worth recording: the call-centre set immediately exposed a bug that read-speech
evaluation could not. Silero VAD at its default threshold (0.5) discards roughly half the speech
in narrowband telephone audio, so whole turns vanished from real calls. Wideband benchmarks never
showed it.

## 2026-11-26 — Language scope: 10 languages + mixed

English, Tamil, Hindi (priority, dedicated models) plus Spanish, French, German, Portuguese,
Italian, Arabic, Mandarin (base model) and mixed en–ta / en–hi. Rationale: meet the PRD's
"10 languages" measure while focusing quality effort on the priority languages.

## 2026-11-26 — Local main engine, cloud backstop

Local is the main engine for every language. Cloud is an opt-in backup for a confirmed
eligibility list (Tamil, en–ta, Hindi, en–hi, and the 10 most-used world languages). Never
automatic, never silent.

## 2026-11-26 — Tamil accuracy via the cloud backstop

Local Tamil is best-effort (~20–25% WER); the PRD's 15% WER is met by enabling the Sarvam
Saaras v4 backstop. Local output is always flagged and both numbers are reported.

## 2026-11-26 — VAD-region timestamps for Indic fine-tunes

The Tamil/Hindi Whisper fine-tunes were trained with timestamp prediction disabled, so we do
not request timestamp tokens; segment times come from Silero VAD speech regions.

## 2026-11-26 — PyAV for decoding

PyAV bundles FFmpeg libraries, so the demo machine needs no system `ffmpeg`.

## 2026-11-26 — Playwright/Chromium for PDF

Correct shaping for Tamil, Devanagari, Arabic (RTL) and CJK with selectable text.

## 2026-11-26 — faster-whisper (CTranslate2) as the local runtime

CPU int8, logprobs, and fine-tune conversion; Qwen3-ASR excluded (no Tamil support).
