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
    for w in windows:
        lang, prob = engine.detect_language(w, logical="base")
        dur = len(w) / float(sample_rate)
        weight[lang] += dur
        prob_sum[lang] += prob * dur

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
    total = len(samples)
    if total < int(min_s * sample_rate):
        return [samples] if total else []
    span = min(total, int(max_s * sample_rate))
    if total <= span:
        return [samples[:span]]
    starts = [int(i * (total - span) / (count - 1)) for i in range(count)]
    return [samples[s:s + span] for s in starts]
