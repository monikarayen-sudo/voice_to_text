"""Model router: map a detected language to a local model + timestamp mode.

The local model is always the main engine. Cloud is never selected here; it is a
separate opt-in backstop (see asr.sarvam_cloud / asr.openai_cloud).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Config

# languages served by the shared base Whisper model
_BASE_LANGS = {"es", "fr", "de", "pt", "it", "ar", "zh"}
# priority languages with dedicated models
_PRIORITY = {"en", "ta", "hi"}


@dataclass
class Route:
    logical: str          # en | ta | hi | base | en_hi
    model_id: str
    timestamp_mode: str   # word | vad_region
    language_hint: str | None


def route(language: str, mixed: bool, cfg: Config) -> Route:
    """Choose the local model and timestamp mode for a detected language."""
    code = (language or "en").lower()

    if mixed and code in {"ta", "hi"}:
        logical = "en+ta" if code == "ta" else "en_hi"
    elif code == "en+ta":
        logical = "en+ta"
    elif code == "en+hi":
        logical = "en_hi"
    elif code in _PRIORITY:
        logical = code
    else:
        # extended and anything else falls to the base model (large-v3 covers 99 languages);
        # never force an English hint on non-English audio.
        logical = "base"

    if logical == "en+ta":
        model_key, hint = "ta", "ta"
    elif logical == "en_hi":
        model_key = "en_hi" if "en_hi" in cfg.asr.models else "base"
        hint = None
    elif logical == "base":
        model_key = "base"
        hint = code if code in _BASE_LANGS else None
    else:
        model_key, hint = logical, code

    timestamp_mode = cfg.timestamp_mode(model_key if model_key in cfg.asr.timestamp_mode else logical)
    return Route(
        logical=model_key,
        model_id=cfg.resolve_model(model_key),
        timestamp_mode=timestamp_mode,
        language_hint=hint,
    )
