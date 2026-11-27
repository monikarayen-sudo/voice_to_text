# Accuracy results

> Living document. Numbers are produced by `vtt eval`; do not publish vendor claims as our results.

## What we are measuring

The customer is a **customer-care company**, so accuracy is measured on calls, not on read
speech:

- agent + customer, two voices, turn-taking;
- **8 kHz telephony** (300–3400 Hz band-limited) with a low noise floor;
- **entities spoken digit by digit** — order IDs, phone numbers, pin codes, amounts, ticket
  numbers;
- **code-mixing inside a turn** for Tanglish/Hinglish.

Languages in scope: **English, Tamil, Hindi, en–ta (Tanglish), en–hi (Hinglish)**.

## Targets

| Language | Metric | Target |
|---|---|---|
| English | WER | ≤ 10% |
| Hindi | WER | ≤ 15% |
| Tamil | WER | ≤ 15% **via the cloud backstop** (local best-effort, reported) |
| en–ta / en–hi | WER | best-effort, reported separately; backstop-eligible |
| all | entity recall | reported per language (no target set yet) |

## Method

- Manifest `eval/manifest_callcentre.jsonl`: 11 call scenarios x 5 conditions = **55 calls**
  (~40 minutes of audio). See `eval/README.md`.
- Secondary set `eval/manifest_fleurs.jsonl` (30 real human clips, en/ta/hi) as a
  real-speech regression check — FLEURS is read speech, not calls.
- Normaliser: Unicode NFC, punctuation removed, whitespace collapsed, Latin lowercased only.
  Devanagari matras/nuktas and Tamil combining marks are **preserved**.
- **Entity recall**: fraction of the call's critical IDs/numbers present verbatim in the
  transcript, with the spaces a speaker pauses on removed (`4 7 2 9` == `4729`). One transposed
  digit counts as a miss, because that is what breaks the agent's lookup.

## Call-centre results

<!-- CALLCENTRE_TABLE -->

<!-- CALLCENTRE_NOTES -->

## Real-speech regression (FLEURS, read speech)

<!-- FLEURS_TABLE -->

These clips are 16 kHz read speech from a different domain. They exist to prove the call-centre
improvements do not trade away real-audio accuracy. They are **not** the product benchmark.

## Fixes found by customer-care evaluation

1. **VAD discarded half of every phone call.** Silero at its default threshold (0.5) detected
   25.6 s of speech in a 58.8 s call instead of 54.6 s — entire agent and customer turns were
   gone, so no amount of ASR quality could recover them. At threshold 0.2 the detected regions
   match wideband exactly. This was invisible on 16 kHz read-speech benchmarks.
2. **Fixed 28 s windows cut turns mid-utterance.** Word-mode chunking merged regions up to a
   hard 28 s limit; the tail of a turn that crossed the boundary was dropped by the decoder.
   Units now break only at speech-region boundaries.
3. **Mandarin was scored as 100% WER** (reference text was space-separated per character). Not a
   model failure; the harness now scores CER for unspaced scripts. (Extended languages are out of
   the current test focus.)
4. **Quiet recordings lost speech.** Whisper normalises its input internally, but Silero VAD is
   energy-based: a −42 dBFS recording was reported as silence. Gain normalisation added before VAD.
5. **Code-mixed calls needed per-unit routing.** Merging an English turn and a Tamil turn into one
   unit forces one language choice for both. Mixed calls are now chunked per VAD region and each
   region is decoded by the model for its own language (English turn → English model, Tamil/Hindi
   turn → fine-tune), with the language taken from the decode itself so no extra pass is paid.
6. **LID cost and accuracy**: LID uses the fast multilingual model, tiled windows, constrained to
   the supported set. Unsupported codes route to the base model rather than being forced to English
   (Hindi was once detected as Urdu and transcribed as English, 30.4% WER → 11.5%).

## Performance

Measured on the demo laptop (CPU int8, 16 threads, real speech):

| model | beam | RTF | note |
|---|---|---|---|
| large-v3-turbo (en) | 1 | **0.64** | 1 hour ≈ 38 min |
| vasista22/whisper-hindi-medium | 1 | **0.75** | 1 hour ≈ 45 min |
| vasista22/whisper-tamil-medium | 1 | **0.65** | 1 hour ≈ 39 min |

Target: RTF ≤ 0.75 (1-hour call in ≤ 45 min). `beam_size` defaults to 1; greedy decoding costs
little accuracy and roughly halves decode time versus beam 5.

Two decoder settings matter as much as the model:

- **Script-aware compression-ratio threshold** — Indic text naturally exceeds 2.4, which made
  faster-whisper re-decode at rising temperature (slow *and* hallucination-prone). Non-Latin
  scripts use 3.0. Tamil whole-file RTF fell 2.91 → 1.03 at beam 5.
- **LID model** — Whisper pads every call to 30 s, so LID windows are full encoder passes. Using
  `large-v3-turbo` for LID instead of `large-v3` removed ~1.2x realtime on short files.

## Caveats

- The call-centre set is **synthetic** (TTS + telephony degradation). Even band-limited, TTS is
  cleaner than a real call, so absolute WER is optimistic. Relative comparisons and entity recall
  are the trustworthy signals. No customer audio is used.
- Tamil/Hindi fine-tunes do not produce reliable word timestamps; segment times come from VAD.
- Cloud backstop numbers are labelled as cloud and never mixed into the local table.
