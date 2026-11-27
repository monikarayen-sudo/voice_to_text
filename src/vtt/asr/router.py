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
_MIXED_ALIASES = {"en+ta": "ta", "en_ta": "ta", "en+hi": "hi", "en_hi": "hi"}


@dataclass
class Route:
    logical: str          # semantic route: en | ta | hi | base | en+ta | en_hi
    model_key: str        # key into cfg.asr.models
    model_id: str
    timestamp_mode: str   # word | vad_region
    language_hint: str | None


def route(language: str, mixed: bool, cfg: Config,
          detected: list[str] | None = None) -> Route:
    """Choose the local model and timestamp mode for a detected language.

    For mixed audio the primary detected language alone is not enough: an
    English-dominant en-ta file still needs the mixed route. `detected` is the
    list of languages that each covered >= mixed_threshold of the speech.
    """
    code = (language or "en").lower()
    seen = set(detected or [])

    if mixed:
        if "ta" in seen or code in {"ta", "en+ta", "en_ta"}:
            logical = "en+ta"
        elif "hi" in seen or code in {"hi", "en+hi", "en_hi"}:
            logical = "en_hi"
        elif code in _PRIORITY:
            logical = code
        else:
            logical = "base"
    elif code in _MIXED_ALIASES:
        logical = "en+ta" if _MIXED_ALIASES[code] == "ta" else "en_hi"
    elif code in _PRIORITY:
        logical = code
    else:
        # extended and anything else falls to the base model (large-v3 covers 99 languages);
        # never force an English hint on non-English audio.
        logical = "base"

    if logical == "en+ta":
        if cfg.asr.mixed_strategy == "indic_model":
            model_key, hint = "ta", "ta"
        else:
            # Base model + per-unit auto language detection: each VAD unit is decoded
            # in its own language, so English turns stay English. Forcing the Tamil
            # fine-tune here would transliterate every English word into Tamil script.
            model_key, hint = "base", None
    elif logical == "en_hi":
        if cfg.asr.mixed_strategy == "indic_model":
            model_key, hint = "hi", "hi"
        else:
            model_key = "en_hi" if "en_hi" in cfg.asr.models else "base"
            hint = None
    elif logical == "base":
        model_key = "base"
        hint = code if code in _BASE_LANGS else None
    else:
        model_key, hint = logical, code

    timestamp_mode = cfg.timestamp_mode(model_key if model_key in cfg.asr.timestamp_mode else logical)
    return Route(
        logical=logical,
        model_key=model_key,
        model_id=cfg.resolve_model(model_key),
        timestamp_mode=timestamp_mode,
        language_hint=hint,
    )
