"""LID escalation: the strong model replaces `tiny` only when it is more confident."""

import numpy as np

from vtt.config import load_config
from vtt.lid import detect

SR = 16000


class EscalationEngine:
    def __init__(self, tiny, strong):
        self.tiny = tiny
        self.strong = strong
        self.calls = []

    def detect_language_full(self, chunk, logical="tiny"):
        self.calls.append(logical)
        best, prob = self.tiny if logical == "tiny" else self.strong
        probs = {best: prob, "en" if best != "en" else "ta": 1.0 - prob}
        return best, prob, probs


def _audio(seconds=10):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def test_uncertain_strong_answer_does_not_override_a_better_cheap_one():
    """ta 0.66 (tiny) vs en 0.48 (turbo) must stay Tamil."""
    cfg = load_config()
    engine = EscalationEngine(tiny=("ta", 0.66), strong=("en", 0.48))
    result = detect(_audio(), engine, cfg)
    assert result.code == "ta"
    assert engine.calls == ["tiny", cfg.asr.lid_strong_model]


def test_confident_strong_answer_replaces_a_weak_cheap_one():
    cfg = load_config()
    engine = EscalationEngine(tiny=("ta", 0.30), strong=("en", 0.91))
    result = detect(_audio(), engine, cfg)
    assert result.code == "en"


def test_confident_cheap_answer_is_never_escalated():
    cfg = load_config()
    engine = EscalationEngine(tiny=("ta", 0.95), strong=("en", 0.99))
    result = detect(_audio(), engine, cfg)
    assert result.code == "ta"
    assert engine.calls == ["tiny"]
