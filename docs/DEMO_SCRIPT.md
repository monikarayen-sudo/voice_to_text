# Demo script (5–7 minutes)

Audience: a customer-care operation. Frame everything around **support calls**, not dictation.

1. **Problem (30 s).** Support calls are reviewed and QA-sampled by hand; most tooling is
   English-centric, and call audio cannot be sent to a third party without consent. Agents also
   need the order ID, not a paragraph.

2. **Live single call (2 min).** Transcribe a Tamil (or Hindi) support call. Show:
   - detected language and the confidence band;
   - timestamps per speaker turn;
   - the **order ID / phone number as digits** in the transcript (spoken digit runs are collapsed
     to numerals), and the note saying it happened;
   - the PDF and TXT with correct Tamil/Devanagari rendering.
   Point at a low-confidence highlight rather than hiding it.

3. **Mixed call (1 min).** Open an en–ta or en–hi report. Point out that English turns stay in
   Latin script and the caller's turns keep their own script, that the file is flagged
   `mixed_language`, and that en–ta/en–hi are on the cloud-backstop list if a guaranteed
   accuracy level is needed.

4. **Batch + resilience (1.5 min).** Queue 4 calls including a corrupt file. Show progress, the
   error log, and that the other 3 finish. Mention `--resume` after an interruption.

5. **Accuracy + cost (1 min).** Show the call-centre table (`docs/ACCURACY.md`): WER, **entity
   recall** for IDs/phone numbers, LID, and RTF per condition. Say plainly where local is weak
   (Hindi/Tamil calls, mixed audio) and that the cloud backstop exists for exactly those.
   Mention cost per minute locally = 0.

6. **Local-first + privacy (30 s).** Local is the main engine for every supported language; cloud
   is opt-in per job and only for the eligibility list; no training on audio; `vtt delete`
   removes audio and reports.

7. **Close (30 s).** What is done, what is next: batching for throughput, diarization for speaker
   labels, real recorded calls instead of synthetic ones.

**Backup:** pre-generated reports and a screen recording in case the machine is slow. Never
improvise accuracy numbers — read them from `docs/ACCURACY.md`.
