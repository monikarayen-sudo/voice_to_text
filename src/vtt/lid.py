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

    @property
    def rtl(self) -> bool:
        return self.code in RTL_LANGS


def detect(samples, engine: AsrEngine, cfg: Config, sample_rate: int = 16000) -> LidResult:
    windows = _windows(samples, sample_rate, count=5, min_s=3.0, max_s=30.0)
    if not windows:
        return LidResult(code="en", name="English", confidence=0.0,
                         low_confidence=True, detected=["en"])

    weight: dict[str, float] = defaultdict(float)
    prob_sum: dict[str, float] = defaultdict(float)
    lid_model = cfg.asr.lid_model
    for w in windows:
        try:
            _lang, prob, all_probs = engine.detect_language_full(w, logical=lid_model)
        except Exception:  # noqa: BLE001
            _lang, prob, all_probs = engine.detect_language(w, logical=lid_model)[0], 0.0, {}
        # constrain to the supported set; pick the best supported language for this window
        if all_probs:
            pairs = all_probs.items() if hasattr(all_probs, "items") else all_probs
            filtered = {k: float(v) for k, v in pairs if k in SUPPORTED_LANGS}
        else:
            filtered = {}
        if filtered:
            best = max(filtered, key=filtered.get)
            best_prob = float(filtered[best])
        else:
            best, best_prob = (_lang if _lang in SUPPORTED_LANGS else "en"), float(prob)
        dur = len(w) / float(sample_rate)
        weight[best] += dur
        prob_sum[best] += best_prob * dur

    total = sum(weight.values()) or 1.0
    ranked = sorted(weight.items(), key=lambda kv: kv[1], reverse=True)
    top_lang, top_weight = ranked[0]
    share = top_weight / total
    confidence = prob_sum[top_lang] / top_weight if top_weight else 0.0

    detected = [lang for lang, w in ranked if w / total >= cfg.lid.mixed_threshold]
    mixed = len([d for d in detected if d != top_lang]) >= 1 and share < 0.70
    runner_up = ranked[1][0] if len(ranked) > 1 else None

    return LidResult(
        code=top_lang,
        name=LANG_NAMES.get(top_lang, top_lang),
        confidence=round(confidence, 3),
        mixed=mixed,
        detected=detected,
        runner_up=runner_up,
        low_confidence=confidence < cfg.lid.min_confidence,
    )


def _windows(samples, sample_rate: int, count: int, min_s: float, max_s: float) -> list:
    """Evenly spaced LID windows that tile the file.

    Long, heavily overlapping windows hide code-switching: a 26 s clip used to get a
    single 26 s window, so Whisper reported one language for the whole file and the
    mixed flag never fired. Tile the file with `count` shorter windows instead, so
    windows land in different speaker turns.
    """
    total = len(samples)
    min_len = int(min_s * sample_rate)
    if total < min_len:
        return [samples] if total else []
    n = max(1, min(count, total // min_len))
    span = max(min_len, min(int(max_s * sample_rate), total // n))
    if n == 1 or total <= span:
        return [samples[:span]]
    starts = [int(i * (total - span) / (n - 1)) for i in range(n)]
    return [samples[s:s + span] for s in starts]
