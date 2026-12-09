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

Measured 27 Nov 2026, demo laptop (CPU int8, 16 threads), `beam_size=1`, default config.
55 calls, ~40 minutes of audio. `entity` = fraction of digit-by-digit IDs (order, phone, pin,
ticket, booking) present verbatim.

| condition | n | WER | CER | entity recall | LID | RTF |
|---|---|---|---|---|---|---|
| English | 11 | **0.186** | 0.095 | **0.833** | 11/11 | 0.76 |
| Tamil | 11 | 0.317 | **0.076** | 0.852 | 11/11 | 1.88 |
| Hindi | 11 | 0.315 | 0.177 | **0.926** | 11/11 | 1.33 |
| en–ta (Tanglish) | 11 | 0.380 | 0.270 | 0.759 | 11/11 | 1.79 |
| en–hi (Hinglish) | 11 | 0.479 | 0.362 | 0.889 | 11/11 | 1.98 |

Reproduce: `vtt eval --manifest eval/manifest_callcentre.jsonl --beam 1 --out results/cc_release`

**How to read this.** Entity recall is the number that matters operationally: an agent needs
`4729138`, not a fluent paragraph. It is 0.83–0.93 per language, and those misses are usually
a single wrong digit, not a missing ID. WER is dominated by things that are *not* caller
content: English loanwords inside Tamil/Hindi speech (the fine-tune writes them in the target
script, the reference keeps them in Latin) and Indian English names/products
("Bright Retail" → "Bright Brind"). CER tells a different story — Tamil **7.6%**, Hindi 17.7% —
so treat WER on Indic languages as a conservative bound.

**Targets.** The PRD targets are English ≤10% and Hindi ≤15% WER on *clear speech*; these are
8 kHz two-speaker calls, so the numbers are not directly comparable to the read-speech table
below. English is 18.6% here versus 8.0% on read speech — the gap is telephony, turn-taking and
spoken IDs, not the model.

**Mixed calls are the weakest case and that is expected.** Turns are decoded by per-language
models, so English stays Latin and Tamil/Hindi keeps its script, but code-switching *inside* a
sentence cannot be split by any per-turn routing. en–ta and en–hi are on the cloud-backstop
list precisely for this.

**Speed.** Only English meets RTF ≤ 0.75 on calls (0.76). Hindi is 1.33, Tamil 1.88, mixed
1.79–1.98. The cause is structural: a call is many short turns and Whisper pads every decode to
a 30 s window, so short turns waste most of the compute. Batch decoding is the planned fix; the
fine-tune models are already the right size (their read-speech RTF is 0.65–0.75).


## Cloud backstop results (Tamil, live)

Measured 9 Dec 2026 on the same 11 Tamil calls, Sarvam Saaras v4 in `transcribe` mode, opt-in via
`vtt eval --allow-cloud`. This is the first live provider run; the adapter had only unit tests before
it.

| view | WER | CER | what it means |
|---|---|---|---|
| raw harness | 0.309 | 0.128 | what the old tables would report |
| spaced digits joined | **0.176** | **0.109** | reference `5 0 0 1 2 3 4` vs ASR `5001234` removed |
| numbers collapsed | **0.129** | **0.070** | reference `ஆயிரத்து இருநூறு` vs provider `1200` also removed |
| local, same calls | 0.317 | 0.076 | the 27 Nov baseline |

Entity recall is **1.000** (every order ID, phone number and pin code present), language detection
11/11, billed cost **USD 0.043** for the run (~7.7 audio minutes at $0.0056/min). Reproduce the
three views without re-decoding:

```powershell
python scripts/score_breakdown.py results/cc_cloud_ta --language ta
```

**How to read this.** The cloud transcript is visibly better content (the local fine-tune writes
"துறை தலைட்டில்" for "Bright Retail"; the provider writes the brand and keeps every entity). But on
the raw metric it is only level with local on WER and *worse* on CER, because the reference spells
numbers out and the provider writes numerals. Local happens to match the reference's style, so it
scores a lower CER while getting the content less right. Once the number style is normalised the
cloud wins on both metrics. The literal ≤15% WER target is still not met (17.6% after the digit
fix, 12.9% on content), so it is reported as not met rather than by redefining the metric.

**Latency.** Cloud RTF is 7.3 on calls (local 1.9): each speech unit is a network round trip and the
local pass still runs first. Cloud is an accuracy backstop, not the fast path.

**Failure and cost discipline.** Any failed unit abandons the provider for that file and keeps the
local transcript, so a report never has a silent hole. Per-file cost is `processing time × $/hour`
plus `cloud audio minutes × rate`, and `vtt eval` rolls it up per language and overall.


## Real-speech regression (FLEURS, read speech)

30 real human clips (10 each), 16 kHz read speech — a different domain, used only to confirm
that changes which help synthetic calls do not hurt real audio.

| language | n | WER | CER | LID | verdict |
|---|---|---|---|---|---|
| en | 10 | **0.080** | 0.031 | 10/10 | **PASS** (≤ 10%) |
| hi | 10 | **0.110** | 0.035 | 10/10 | **PASS** (≤ 15%) |
| ta | 10 | 0.226 | 0.126 | 10/10 | above target; **0.127 excluding one loop** |

Tamil's mean is dominated by a single clip (`ta_07`, 16.2 s, WER 1.125) where the fine-tune
repeats the sentence. Excluding it, Tamil is **12.7% WER / 4.0% CER** — inside the 15% target
locally, without the cloud backstop.

`ta_07` is the price of the call-centre unit cap: the clip is two clauses separated by a 1.15 s
pause, which is indistinguishable from a speaker turn without diarization, so it decodes as two
units and the model repeats. Calls need the short cap (a 24 s unit silently dropped ~15 s of
speech); read speech does not. The repetition is flagged `hallucination` in the report, and
`collapse_repeats` removes the exact and near-exact forms.

These clips are not the product benchmark: they are read news sentences, not calls.

## Fixes found by customer-care evaluation

1. **VAD discarded half of every phone call.** Silero at its default threshold (0.5) detected
   25.6 s of speech in a 58.8 s call instead of 54.6 s — entire agent and customer turns were
   gone, so no amount of ASR quality could recover them. At threshold 0.2 the detected regions
   match wideband exactly. Invisible on 16 kHz read-speech benchmarks.
2. **The fine-tunes silently truncated long merged units.** A 24 s unit holding three turns
   produced one turn; ~15 s of speech vanished with no error and no low-confidence flag. Merged
   turns are now capped at 10 s (a single continuous utterance keeps its natural length —
   splitting a real sentence costs accuracy).
3. **Spoken IDs were unusable.** Tamil/Hindi models write `4 7 2 9 1 3 8` as number words. Digit
   runs are collapsed to numerals; entity recall went from 0.0 to 0.85–0.93 on the affected
   calls. Prose amounts are deliberately left as words.
4. **Mixed calls were routed as monolingual.** File-level LID called an English–Hindi call "Hindi"
   and the Hindi model transliterated every English turn into Devanagari (WER 0.91). Mixedness is
   now decided per speech region, and the Indic language by one pooled call on a strong model.
5. **LID cost ~1.1× realtime** because Whisper pads every window to 30 s. LID now uses `tiny`
   (RTF 0.01) and escalates only when a window is ambiguous — which matters, because `tiny`
   called a 6 s Tamil clip Italian at 0.61 and the router then transcribed it as Italian.
6. **Decoder fallback re-decoded Tamil at six temperatures.** Tamil call audio sits at ~3.1
   compression ratio with correct text. The decoder bar is now separate from the confidence flag
   (4.0 vs 3.0): 117 s → 10 s for a 27 s window. Retrying does not fix the repetition loop, so
   that is handled by collapse + flags instead.
7. **Repetition loops with one differing word** escaped the exact-match collapse. The rule is now
   periodicity over disjoint blocks; verified not to touch any of 85 other transcripts.
8. **Quiet recordings lost speech.** Whisper normalises its input internally, but Silero VAD is
   energy-based: a −42 dBFS recording was reported as silence. Gain normalisation added before VAD.
9. **TXT timestamps were a second late** whenever the fraction was ≥ .5: `_hmsms` rounded the
   seconds and the milliseconds separately, so 1.808 rendered as `00:00:02.808`. In a Tanglish
   call this made consecutive lines appear out of order (a line ended 16.856, the next began
   16.176) even though the canonical JSON was correct. Now rounded once, in milliseconds.
10. **LID escalation accepted a *less* confident strong answer.** Escalation replaced `tiny`'s
   answer with turbo's whenever turbo returned anything, so on a 90 s Tanglish call a pure-Tamil
   30 s window went `ta 0.66 → en 0.48` and the report header said `Language: English (en)` for a
   call that is 84% Tamil by duration. The strong answer is now used only when it is at least as
   confident as the cheap one; the same call now reports `Tamil (ta)`, mixed.
11. **Long mixed regions were summarised, not transcribed.** On a 68 s Tanglish call the agent's
   return instructions lived inside one 51 s region. Decoded in one pass, the Tamil fine-tune
   dropped the middle ("open the website, click, select the reason, print the label, pack it,
   they pick it up") and kept only the caller's question and the closing thanks. The same audio
   in 10 s pieces produced all of it, so code-mixed regions are now capped at 10 s like merged
   turns. Monolingual regions deliberately keep 28 s: applying the 10 s cap there cost
   read-speech Hindi 11 points of WER (11.0% -> 22.4%), caught by the FLEURS regression before
   it shipped.

## Performance

Measured on the demo laptop (CPU int8, 16 threads, real speech):

| model | beam | RTF | note |
|---|---|---|---|
| large-v3-turbo (en) | 1 | **0.64** | 1 hour ≈ 38 min |
| vasista22/whisper-hindi-medium | 1 | **0.75** | 1 hour ≈ 45 min |
| vasista22/whisper-tamil-medium | 1 | **0.65** | 1 hour ≈ 39 min |

Those are single-call benchmarks on concatenated read speech. **Call audio is slower** — see the
per-condition RTF in the call-centre table (English 0.76, Hindi 1.33, Tamil 1.88, mixed ~1.9)
because every short turn pays for a 30 s encoder window. Target: RTF ≤ 0.75 (1 h in ≤ 45 min).
`beam_size` defaults to 1; greedy decoding costs little accuracy and roughly halves decode time
versus beam 5.

Two decoder settings matter as much as the model:

- **Two compression-ratio bars.** Indic text naturally exceeds the Latin 2.4 threshold. The
  confidence *flag* uses 3.0 and the decoder *fallback* uses 4.0, because every fallback retry
  re-decodes the window: at 3.0, Tamil call audio (~3.1) was re-decoded at six temperatures,
  117 s of compute for a 27 s window vs 10 s.
- **LID model** — Whisper pads every call to 30 s, so each LID window is a full encoder pass. LID
  runs on `tiny` (~0.01 RTF) and escalates to turbo only when a window is ambiguous; using a large
  model for LID cost ~1.1× realtime on its own.

## Caveats

- The call-centre set is **synthetic** (TTS + telephony degradation). Even band-limited, TTS is
  cleaner than a real call, so absolute WER is optimistic. Relative comparisons and entity recall
  are the trustworthy signals. No customer audio is used.
- Tamil/Hindi fine-tunes do not produce reliable word timestamps; segment times come from VAD.
- Cloud backstop numbers are labelled as cloud and never mixed into the local table.
- Alphanumeric references read as letters ("R D 5 5 2 0 1 4") are still written as words in the
  Indic script by the fine-tunes; digit runs are converted, letters are not. This is tracked as a
  soft entity, not counted in the digit entity recall.
- Two runs of the same clip can differ when the model is on the edge of a repetition loop; the
  collapse rule plus the quality flag make that visible rather than silent.
