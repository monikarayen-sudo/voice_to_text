"""Download a small real eval set from FLEURS (Hugging Face datasets-server).

Creates eval/audio/{id}.wav, eval/references/{id}.txt and eval/manifest_fleurs.jsonl.
FLEURS is CC-BY-4.0 and used for evaluation only, never shipped.

Usage:
    python scripts/fetch_fleurs.py --configs en_us ta_in hi_in --count 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx  # noqa: E402

ROWS_API = "https://datasets-server.huggingface.co/rows"
LANG_CODE = {"en_us": "en", "ta_in": "ta", "hi_in": "hi", "es_419": "es", "fr_fr": "fr",
             "de_de": "de", "pt_br": "pt", "it_it": "it", "ar_eg": "ar", "cmn_hans_cn": "zh"}


def fetch_rows(config: str, split: str, offset: int, length: int) -> list[dict]:
    params = {"dataset": "google/fleurs", "config": config, "split": split,
              "offset": offset, "length": length}
    resp = httpx.get(ROWS_API, params=params, timeout=120)
    resp.raise_for_status()
    return resp.json().get("rows", [])


def audio_src(cell) -> str | None:
    if isinstance(cell, list) and cell:
        return cell[0].get("src")
    if isinstance(cell, dict):
        return cell.get("src")
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=["en_us", "ta_in", "hi_in"])
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--audio-dir", type=Path, default=Path("eval/audio"))
    parser.add_argument("--ref-dir", type=Path, default=Path("eval/references"))
    parser.add_argument("--manifest", type=Path, default=Path("eval/manifest_fleurs.jsonl"))
    args = parser.parse_args()

    args.audio_dir.mkdir(parents=True, exist_ok=True)
    args.ref_dir.mkdir(parents=True, exist_ok=True)
    manifest_lines: list[str] = []

    with httpx.Client(timeout=180, follow_redirects=True) as client:
        for config in args.configs:
            code = LANG_CODE.get(config, config.split("_")[0])
            rows = fetch_rows(config, args.split, 0, args.count)
            for i, item in enumerate(rows):
                row = item["row"]
                src = audio_src(row.get("audio"))
                if not src:
                    continue
                item_id = f"{code}_{i:02d}"
                wav = args.audio_dir / f"{item_id}.wav"
                if not wav.exists():
                    audio = client.get(src)
                    audio.raise_for_status()
                    wav.write_bytes(audio.content)
                ref = args.ref_dir / f"{item_id}.txt"
                ref.write_text(row.get("transcription", ""), encoding="utf-8")
                entry = {
                    "id": item_id,
                    "path": f"audio/{item_id}.wav",
                    "language": code,
                    "reference": f"references/{item_id}.txt",
                    "condition": "clear",
                    "speakers": 1,
                    "duration_s": round(row.get("num_samples", 0) / 16000.0, 1),
                    "license": "cc-by-4.0",
                }
                manifest_lines.append(json.dumps(entry, ensure_ascii=False))
                print(f"  {item_id}: {wav.name} ({wav.stat().st_size} bytes)")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"wrote {len(manifest_lines)} items -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
