"""Download base models and convert fine-tunes to CTranslate2 int8.

Usage:
    python scripts/fetch_models.py en ta hi base
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vtt.config import load_config  # noqa: E402
from vtt.models_setup import prepare  # noqa: E402
from vtt.storage import ensure_dirs  # noqa: E402


def main(argv: list[str]) -> int:
    cfg = load_config()
    ensure_dirs(cfg)
    targets = argv or ["en", "ta", "hi", "base"]
    results = prepare(cfg, targets)
    for logical, path in results.items():
        print(f"{logical:12} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
