# Market analysis (draft)

> Placeholder. To be completed for the mid-point review (target: 6 Dec 2026).

## Problem

Manual transcription is slow, English-centric, and privacy-sensitive. Teams with Indian-language
audio (Tamil, Hindi, code-switched English–Indic) are poorly served: mainstream tools either do
not support the languages well or require sending sensitive audio to a third party.

## Our position

- **Local-first**, CPU-capable, no data leaves the machine by default.
- **Priority on Tamil + Hindi**, the accuracy weak spots for generic tools.
- **Code-switching** (English–Tamil, English–Hindi) handled explicitly and flagged.
- **Deterministic reports** (PDF + TXT) with confidence flags — auditable, not a chat transcript.

## Landscape (to verify before submission)

- Cloud ASR: OpenAI `gpt-transcribe`, Sarvam Saaras v4, Deepgram, AssemblyAI, Azure.
- Open ASR: Whisper large-v3, Whisper large-v3-turbo, Indic fine-tunes, Qwen3-ASR (no Tamil).

## Cost comparison (indicative)

| Option | Cost / audio minute |
|---|---|
| Local (this tool) | hardware/electricity only |
| Sarvam Saaras v4 | ~₹0.49 (~$0.006) |
| OpenAI `gpt-transcribe` | ~$0.0045 |

Verify prices before submission; never present an estimate as a bill.

## Differentiators

1. Tamil/Hindi quality via fine-tunes + VAD-region timestamps.
2. Privacy by default with an explicit, auditable cloud backstop.
3. One PDF + one TXT per recording, self-contained and explainable.
