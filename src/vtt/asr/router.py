"""Model router: map a detected language to a local model + timestamp mode.

The local model is always the main engine. Cloud is never selected here; it is a
separate opt-in backstop (see asr.sarvam_cloud / asr.openai_cloud).
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    # Languages present in the call, used to keep per-region labels plausible
    # (a 3 s region easily looks like the wrong language on its own).
    candidates: list[str] = field(default_factory=list)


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

    if logical in {"en+ta", "en_hi"}:
        # Mixed audio: one VAD unit per speaker turn, and each unit is decoded by the
        # model for its own language (see pipeline._mixed_unit_route). Timing therefore
        # comes from the VAD region, not from word timestamps.
        timestamp_mode = "vad_region"
        if cfg.asr.mixed_strategy == "indic_model":
            # force the Indic fine-tune for every unit (all text in that script)
            model_key = "ta" if logical == "en+ta" else "hi"
            hint = model_key
        elif cfg.asr.mixed_strategy == "base_per_chunk":
            # one model for the whole file, auto language detection per unit
            model_key = "base" if logical == "en+ta" else (
                "en_hi" if "en_hi" in cfg.asr.models else "base"
            )
            hint = None
        else:
            # per_unit_route (default): base model is the fallback when a unit's
            # language is ambiguous; confident units use en / ta / hi models.
            model_key, hint = "base", None
    elif logical == "base":
        model_key = "base"
        hint = code if code in _BASE_LANGS else None
        timestamp_mode = cfg.timestamp_mode("base")
    else:
        model_key, hint = logical, code
        timestamp_mode = cfg.timestamp_mode(model_key)

    return Route(
        logical=logical,
        model_key=model_key,
        model_id=cfg.resolve_model(model_key),
        timestamp_mode=timestamp_mode,
        language_hint=hint,
        candidates=[c for c in (detected or []) if c],
    )
