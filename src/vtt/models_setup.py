"""Model preparation: download base models and convert Whisper fine-tunes to CTranslate2.

Base models (large-v3, large-v3-turbo) are downloaded as pre-converted CTranslate2
models by faster-whisper. Fine-tunes (Tamil/Hindi) are converted once with
``ct2-transformers-converter --quantization int8`` and cached under data/models/<slug>.
"""

from __future__ import annotations

from pathlib import Path

from .config import Config, _slug
from .logging import get_logger

log = get_logger("models")

# faster-whisper knows these names and downloads pre-converted CTranslate2 models
PRETRAINED_SIZES = {
    "tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en",
    "large-v1", "large-v2", "large-v3", "large", "large-v3-turbo", "turbo",
    "distil-large-v2", "distil-medium.en", "distil-small.en", "distil-large-v3",
}

# logical name -> fallback HF id when the primary is a placeholder/manual download
FALLBACK_IDS: dict[str, str] = {
    "hi": "vasista22/whisper-hindi-medium",
}

LOGICALS = ["en", "ta", "ta_fallback", "hi", "hi_fallback", "base", "en_hi"]


def is_pretrained(model_id: str) -> bool:
    return model_id in PRETRAINED_SIZES or "/" not in model_id


def download_base(model_id: str) -> str:
    """Download a pre-converted CTranslate2 whisper model (returns cache path)."""
    from faster_whisper.utils import download_model

    log.info("downloading base model %s", model_id)
    return download_model(model_id)


def convert_finetune(model_id: str, out_dir: Path) -> Path:
    """Convert a HF Transformers Whisper fine-tune to CTranslate2 int8."""
    from ctranslate2.converters import TransformersConverter

    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        if any(out_dir.iterdir()):
            log.info("already converted: %s", out_dir)
            return out_dir
        # empty dir left by a previous failed attempt; the converter refuses it
        out_dir.rmdir()
    log.info("converting %s -> %s (int8)", model_id, out_dir)
    converter = TransformersConverter(model_id)
    converter.convert(str(out_dir), quantization="int8", force=False)
    return out_dir


def prepare(cfg: Config, logicals: list[str]) -> dict[str, str]:
    """Download/convert the requested logical models. Returns {logical: path_or_id}."""
    results: dict[str, str] = {}
    for logical in logicals:
        model_id = cfg.model_id(logical)
        if is_pretrained(model_id):
            try:
                results[logical] = download_base(model_id)
            except Exception as exc:  # noqa: BLE001
                log.error("failed to download %s: %s", model_id, exc)
                results[logical] = model_id
            continue

        target = cfg.models_dir / _slug(model_id)
        if target.exists() and any(target.iterdir()):
            log.info("already converted: %s", target)
            results[logical] = str(target)
            continue
        try:
            convert_finetune(model_id, target)
            results[logical] = str(target)
        except Exception as exc:  # noqa: BLE001
            log.error("failed to convert %s: %s", model_id, exc)
            results[logical] = model_id
    return results


def cached_models(cfg: Config) -> list[tuple[str, str, bool]]:
    """Return (logical, model_id, available) for configured models."""
    out: list[tuple[str, str, bool]] = []
    for logical in LOGICALS:
        if logical not in cfg.asr.models:
            continue
        model_id = cfg.model_id(logical)
        if is_pretrained(model_id):
            out.append((logical, model_id, True))
        else:
            target = cfg.models_dir / _slug(model_id)
            out.append((logical, model_id, target.exists() and any(target.iterdir())))
    return out
