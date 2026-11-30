"""Language identification.

Primary: aggregate Whisper language detection over several evenly spaced windows.
Mixed detection: if no single language dominates the detected speech, mark mixed and
list the languages seen. Low confidence is flagged, never guessed silently.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .asr.faster_whisper import AsrEngine
from .config import Config

LANG_NAMES: dict[str, str] = {
    "en": "English", "ta": "Tamil", "hi": "Hindi", "es": "Spanish", "fr": "French",
    "de": "German", "pt": "Portuguese", "it": "Italian", "ar": "Arabic",
    "zh": "Mandarin Chinese", "bn": "Bengali", "ru": "Russian", "ur": "Urdu",
}
RTL_LANGS = {"ar", "ur", "fa", "he"}

# Local ASR covers exactly these languages; LID is constrained to this set so that
# acoustically close pairs (e.g. Hindi vs Urdu) do not route to an unsupported language.
SUPPORTED_LANGS = {"en", "ta", "hi", "es", "fr", "de", "pt", "it", "ar", "zh"}
# Languages that get a second decode with their own fine-tune on code-mixed audio.
INDIC_REFINE = {"ta", "hi"}


@dataclass
class LidResult:
    code: str
    name: str
    confidence: float
    mixed: bool = False
    detected: list[str] = field(default_factory=list)
    runner_up: str | None = None
    low_confidence: bool = False
    # Share of speech duration attributed to each language (sums to ~1). Call-centre
    # audio often has one language dominant but a real second language present; routing
    # needs the shares, not just the winner.
    shares: dict[str, float] = field(default_factory=dict)

    @property
    def rtl(self) -> bool:
        return self.code in RTL_LANGS


def detect(samples, engine: AsrEngine, cfg: Config, sample_rate: int = 16000) -> LidResult:
    # Few, long windows: language ID on a 3-8 s snippet is unreliable (Tamil and Hindi
    # are easily confused), and `tiny` is cheap enough that a 30 s window costs nothing.
    # Code-switching is handled per VAD region, not here.
    windows = _windows(samples, sample_rate, count=3, min_s=3.0, max_s=30.0)
    if not windows:
        return LidResult(code="en", name="English", confidence=0.0,
                         low_confidence=True, detected=["en"])

    weight: dict[str, float] = defaultdict(float)
    prob_sum: dict[str, float] = defaultdict(float)
    lid_model = cfg.asr.lid_model
    strong_model = cfg.asr.lid_strong_model
    for w in windows:
        best, best_prob, _filtered = _window_language(w, engine, cfg, lid_model)
        # `tiny` is very cheap but on short or noisy audio it can be confidently wrong
        # (a 6 s Tamil clip scored Italian 0.61, while turbo scored Tamil 0.92). Escalate
        # to the strong model instead of trusting a low-margin answer.
        if best_prob < cfg.lid.escalate_below and strong_model != lid_model:
            strong_best, strong_prob, strong_filtered = _window_language(
                w, engine, cfg, strong_model
            )
            # Only accept the strong answer when it clears the ambiguity bar *and* beats
            # the cheap one. A 30 s mostly-Tamil window scored ta 0.66 with `tiny` and
            # en 0.48 with turbo; taking any non-empty answer flipped it to English and
            # made a Tanglish call report English as its primary language. A weak strong
            # answer (0.51) is no better evidence than a weak cheap one (0.36).
            if (
                strong_filtered
                and strong_prob >= best_prob
                and strong_prob >= cfg.lid.escalate_below
            ):
                best, best_prob = strong_best, strong_prob
        dur = len(w) / float(sample_rate)
        weight[best] += dur
        prob_sum[best] += best_prob * dur

    total = sum(weight.values()) or 1.0
    ranked = sorted(weight.items(), key=lambda kv: kv[1], reverse=True)
    top_lang, top_weight = ranked[0]
    share = top_weight / total
    confidence = prob_sum[top_lang] / top_weight if top_weight else 0.0
    shares = {lang: round(w / total, 3) for lang, w in ranked}

    detected = [lang for lang, s in shares.items() if s >= cfg.lid.mixed_threshold]
    # A call is mixed when a second language covers a real share of the speech, even if
    # one language is clearly dominant (an English agent with a Hindi caller is 70/30).
    mixed = len(detected) >= 2 and share < 0.90
    runner_up = ranked[1][0] if len(ranked) > 1 else None

    return LidResult(
        code=top_lang,
        name=LANG_NAMES.get(top_lang, top_lang),
        confidence=round(confidence, 3),
        mixed=mixed,
        detected=detected,
        runner_up=runner_up,
        low_confidence=confidence < cfg.lid.min_confidence,
        shares=shares,
    )


def _window_language(window, engine: AsrEngine, cfg: Config, logical: str):
    """Best supported language + probability for one window, using `logical`'s model."""
    try:
        _lang, prob, all_probs = engine.detect_language_full(window, logical=logical)
    except Exception:  # noqa: BLE001
        try:
            _lang, prob = engine.detect_language(window, logical=logical)
        except Exception:  # noqa: BLE001
            return "en", 0.0, {}
        all_probs = {}
    if all_probs:
        pairs = all_probs.items() if hasattr(all_probs, "items") else all_probs
        filtered = {k: float(v) for k, v in pairs if k in SUPPORTED_LANGS}
    else:
        filtered = {}
    if filtered:
        best = max(filtered, key=filtered.get)
        return best, float(filtered[best]), filtered
    best = _lang if _lang in SUPPORTED_LANGS else "en"
    return best, float(prob), {}


def _windows(samples, sample_rate: int, count: int, min_s: float, max_s: float) -> list:
    """Evenly spaced LID windows that each cover as much audio as Whisper allows.

    Short windows hide code-switching *and* misclassify closely related languages, so
    windows are up to `max_s` long and overlap when the file is longer.
    """
    total = len(samples)
    min_len = int(min_s * sample_rate)
    if total < min_len:
        return [samples] if total else []
    span = min(total, int(max_s * sample_rate))
    if total <= span or count <= 1:
        return [samples[:span]]
    starts = [int(i * (total - span) / (count - 1)) for i in range(count)]
    return [samples[s:s + span] for s in starts]
