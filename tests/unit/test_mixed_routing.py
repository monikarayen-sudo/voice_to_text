"""Unit tests for per-unit model routing on code-mixed audio."""

from types import SimpleNamespace

from vtt.config import load_config
from vtt.pipeline import _mixed_unit_route


class FakeEngine:
    def __init__(self, probs):
        self.probs = probs

    def detect_language_full(self, chunk, logical="base"):
        return max(self.probs, key=self.probs.get), max(self.probs.values()), self.probs


def _rt(logical):
    return SimpleNamespace(logical=logical)


def test_english_unit_uses_english_model():
    cfg = load_config()
    engine = FakeEngine({"en": 0.97, "ta": 0.01, "hi": 0.01})
    assert _mixed_unit_route(engine, None, cfg, _rt("en+ta")) == ("en", "en")


def test_tamil_unit_uses_tamil_model():
    cfg = load_config()
    engine = FakeEngine({"en": 0.02, "ta": 0.95})
    assert _mixed_unit_route(engine, None, cfg, _rt("en+ta")) == ("ta", "ta")


def test_hindi_unit_uses_hindi_model():
    cfg = load_config()
    engine = FakeEngine({"en": 0.05, "hi": 0.92})
    assert _mixed_unit_route(engine, None, cfg, _rt("en_hi")) == ("hi", "hi")


def test_ambiguous_unit_falls_back_to_base_auto_detect():
    cfg = load_config()
    engine = FakeEngine({"en": 0.40, "ta": 0.35})
    assert _mixed_unit_route(engine, None, cfg, _rt("en+ta")) == ("base", None)


def test_language_outside_the_pair_falls_back():
    cfg = load_config()
    # Telugu should not be forced into the English/Tamil pair
    engine = FakeEngine({"te": 0.9, "ta": 0.1})
    assert _mixed_unit_route(engine, None, cfg, _rt("en+ta")) == ("base", None)


def test_lid_failure_falls_back():
    cfg = load_config()

    class Boom:
        def detect_language_full(self, chunk, logical="base"):
            raise RuntimeError("model unavailable")

    assert _mixed_unit_route(Boom(), None, cfg, _rt("en+hi")) == ("base", None)
