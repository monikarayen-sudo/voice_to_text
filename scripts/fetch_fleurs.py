"""Download a small real eval set from FLEURS (Hugging Face datasets-server).

Creates eval/audio/{id}.wav, eval/references/{id}.txt and a manifest JSONL.
FLEURS is CC-BY-4.0 and used for evaluation only, never shipped.

Usage:
    python scripts/fetch_fleurs.py --configs en_us ta_in hi_in --count 10

Some FLEURS configs (e.g. es_419, it_it) have a parquet row group larger than the
datasets-server 300 MB scan limit. Those configs are fetched from the Hub's
auto-converted parquet files instead (needs `pyarrow`, cached under eval/.cache).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx  # noqa: E402

ROWS_API = "https://datasets-server.huggingface.co/rows"
PARQUET_TREE = "https://huggingface.co/api/datasets/google/fleurs/tree/refs%2Fconvert%2Fparquet"
PARQUET_FILE = "https://huggingface.co/datasets/google/fleurs/resolve/refs%2Fconvert%2Fparquet"
LANG_CODE = {"en_us": "en", "ta_in": "ta", "hi_in": "hi", "es_419": "es", "fr_fr": "fr",
             "de_de": "de", "pt_br": "pt", "it_it": "it", "ar_eg": "ar", "cmn_hans_cn": "zh"}


def fetch_rows(config: str, split: str, offset: int, length: int) -> list[dict]:
    """Rows from the datasets-server API, normalized to a common shape."""
    params = {"dataset": "google/fleurs", "config": config, "split": split,
              "offset": offset, "length": length}
    resp = httpx.get(ROWS_API, params=params, timeout=120)
    resp.raise_for_status()
    out = []
    for item in resp.json().get("rows", []):
        row = item["row"]
        out.append({
            "audio_src": audio_src(row.get("audio")),
            "audio_bytes": None,
            "transcription": row.get("transcription", ""),
            "num_samples": row.get("num_samples", 0),
        })
    return out


def fetch_rows_parquet(config: str, split: str, offset: int, length: int,
                       cache_dir: Path) -> list[dict]:
    """Fallback for configs whose parquet row group exceeds the rows-API limit."""
    import pyarrow.parquet as pq

    tree = httpx.get(f"{PARQUET_TREE}/{config}/{split}", timeout=60)
    tree.raise_for_status()
    files = [f["path"] for f in tree.json() if f["path"].endswith(".parquet")]
    if not files:
        raise RuntimeError(f"no parquet files for {config}/{split}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    seen = 0
    for path in files:
        local = cache_dir / path.replace("/", "__")
        if not local.exists():
            with httpx.stream("GET", f"{PARQUET_FILE}/{path}", follow_redirects=True,
                              timeout=1800) as resp:
                resp.raise_for_status()
                with local.open("wb") as fh:
                    for chunk in resp.iter_bytes(1 << 20):
                        fh.write(chunk)
        table = pq.read_table(local, columns=["audio", "transcription", "num_samples"])
        data = table.to_pydict()
        for audio, text, n_samples in zip(data["audio"], data["transcription"],
                                          data["num_samples"], strict=True):
            if seen < offset:
                seen += 1
                continue
            if len(rows) >= length:
                return rows
            rows.append({
                "audio_src": None,
                "audio_bytes": audio.get("bytes") if isinstance(audio, dict) else audio,
                "transcription": text,
                "num_samples": n_samples,
            })
            seen += 1
    return rows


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
    parser.add_argument("--cache-dir", type=Path, default=Path("eval/.cache"))
    parser.add_argument("--manifest", type=Path, default=Path("eval/manifest_fleurs.jsonl"))
    args = parser.parse_args()

    args.audio_dir.mkdir(parents=True, exist_ok=True)
    args.ref_dir.mkdir(parents=True, exist_ok=True)
    manifest_lines: list[str] = []

    with httpx.Client(timeout=180, follow_redirects=True) as client:
        for config in args.configs:
            code = LANG_CODE.get(config, config.split("_")[0])
            try:
                rows = fetch_rows(config, args.split, 0, args.count)
            except httpx.HTTPStatusError as exc:
                print(f"  {config}: rows API failed ({exc.response.status_code}); "
                      "using parquet fallback")
                rows = fetch_rows_parquet(config, args.split, 0, args.count, args.cache_dir)
            for i, row in enumerate(rows):
                src = row["audio_src"]
                if not src and not row["audio_bytes"]:
                    continue
                item_id = f"{code}_{i:02d}"
                wav = args.audio_dir / f"{item_id}.wav"
                if not wav.exists():
                    data = row["audio_bytes"]
                    if data is None:
                        audio = client.get(src)
                        audio.raise_for_status()
                        data = audio.content
                    wav.write_bytes(data)
                ref = args.ref_dir / f"{item_id}.txt"
                ref.write_text(row["transcription"], encoding="utf-8")
                entry = {
                    "id": item_id,
                    "path": f"audio/{item_id}.wav",
                    "language": code,
                    "reference": f"references/{item_id}.txt",
                    "condition": "clear",
                    "speakers": 1,
                    "duration_s": round(row["num_samples"] / 16000.0, 1),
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
