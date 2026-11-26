# Decisions (ADR log)

One entry per significant choice. Keep it short.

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
