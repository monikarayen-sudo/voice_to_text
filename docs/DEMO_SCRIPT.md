# Demo script (5–7 minutes)

1. **Problem (30 s).** Manual transcription is slow, English-centric, and privacy-sensitive.
2. **Live single file (2 min).** Upload a Tamil (or Hindi) clip. Show detected language,
   timestamps, confidence, and the generated PDF/TXT with correct script rendering. Point at a
   low-confidence highlight.
3. **Batch + resilience (1.5 min).** Queue 4 files including a corrupt one. Show progress, the
   error log, and that the other 3 finish.
4. **Mixed language (1 min).** Open an en–ta or en–hi report; point out the mixed-language flag
   and the best-effort note. (If diarization was implemented, show speaker labels; otherwise
   explain it is deferred.)
5. **Accuracy + cost (1 min).** Show the per-language WER/CER table, LID accuracy, RTF, and
   cost/minute vs the cloud list price. Point out Tamil's 15% target via the cloud backstop.
6. **Local-first + privacy (30 s).** Local is the main engine for every language; cloud is an
   opt-in backup for the eligibility list; no training on audio; deletion command.
7. **Close (30 s).** Must features done; 10 languages + 2 mixed supported; next steps.

**Backup:** pre-generated reports and a recorded screen capture in case the live machine is slow.
