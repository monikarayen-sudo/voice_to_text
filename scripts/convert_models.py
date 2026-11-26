"""Convert Whisper fine-tunes to CTranslate2 int8 under data/models/.

Usage:
    python scripts/convert_models.py ta hi
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vtt.config import _slug, load_config  # noqa: E402
from vtt.models_setup import convert_finetune, is_pretrained  # noqa: E402


def main(argv: list[str]) -> int:
    cfg = load_config()
    logicals = argv or ["ta", "hi"]
    for logical in logicals:
        model_id = cfg.model_id(logical)
        if is_pretrained(model_id):
            print(f"{logical}: {model_id} is a base model; nothing to convert")
            continue
        target = cfg.models_dir / _slug(model_id)
        convert_finetune(model_id, target)
        print(f"{logical:12} -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
