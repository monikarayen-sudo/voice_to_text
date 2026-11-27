# Evaluation set

`manifest.jsonl` lists the recordings used for accuracy measurement.

- Audio goes in `eval/audio/` and is **gitignored** (do not commit speech).
- Human-checked references go in `eval/references/{id}.txt`.
- Sources:
  - FLEURS (`en_us`, `ta_in`, `hi_in`, `es_419`, `fr_fr`, `de_de`, `pt_br`, `it_it`, `ar_eg`,
    `cmn_hans_cn`) for reproducible read-speech references (eval only, never shipped).
  - Consented team recordings for conversational/interview and code-switched clips.

## Manifests

| file | contents |
|---|---|
| `manifest_fleurs.jsonl` | 30 clips: 10 each for en, ta, hi |
| `manifest_fleurs_extended.jsonl` | 70 clips: 10 each for es, fr, de, pt, it, ar, zh |
| `manifest_fleurs_mixed.jsonl` | 10 clips: 5 sentence-level en+ta, 5 en+hi (built from FLEURS turns) |
| `manifest_all.jsonl` | all 110 clips above, for one full run |
| `manifest.jsonl` | older hand-made set (kept for reference) |

Build the audio and references:

```powershell
.\.venv\Scripts\python scripts\fetch_fleurs.py --configs en_us ta_in hi_in --count 10
.\.venv\Scripts\python scripts\fetch_fleurs.py --configs es_419 fr_fr de_de pt_br it_it ar_eg cmn_hans_cn --count 10 --manifest eval\manifest_fleurs_extended.jsonl
.\.venv\Scripts\python scripts\make_mixed_eval.py --pairs en:ta en:hi --count 5
```

`es_419` and `it_it` exceed the datasets-server row-group limit, so the fetcher falls back to
the Hub's parquet files (cached in `eval/.cache/`, needs `pyarrow`).

The mixed set is **sentence-level** code-switching (alternating English and Tamil/Hindi turns
with short silences). Real Tanglish/Hinglish also switches inside a sentence, which local models
do not handle well; treat the mixed numbers as a proxy and use the cloud backstop for production
code-mixed audio. Compare the two local strategies with
`--mixed-strategy base_per_chunk|indic_model`.

Run:

```powershell
.\.venv\Scripts\python -m vtt.cli eval --manifest eval\manifest_all.jsonl --beam 1 --out results\fleurs_all
```

Outputs per run: `per_file.csv` (hypothesis per clip), `per_language.csv` (WER/CER/LID/RTF),
`confusion.csv` (expected vs detected language).
