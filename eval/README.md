# Evaluation set

`manifest.jsonl` lists the recordings used for accuracy measurement.

- Audio goes in `eval/audio/` and is **gitignored** (do not commit speech).
- Human-checked references go in `eval/references/{id}.txt`.
- Priority languages (en, ta, hi) need more references than the extended seven.
- Sources:
  - FLEURS (`en_us`, `ta_in`, `hi_in`, `es_419`, `fr_fr`, `de_de`, `pt_br`, `it_it`, `ar_eg`,
    `cmn_hans_cn`) for reproducible read-speech references (eval only, never shipped).
  - Consented team recordings for conversational/interview and code-switched clips.

Run: `.venv\Scripts\python -m vtt.cli eval --manifest eval/manifest.jsonl --out results`
