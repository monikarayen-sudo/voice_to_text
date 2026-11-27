"""Unit tests for per-unit model routing on code-mixed audio.

The first decode *is* the language ID (the fast multilingual model reports the
language it picked), so these tests drive a fake engine that records which model
each unit was decoded with.
"""

from vtt.asr.base import AsrResult, AsrSegment
from vtt.config import load_config
from vtt.pipeline import _mixed_unit_transcribe


class FakeEngine:
    """Decodes with whatever language the caller hints; auto-detect returns `auto`."""

    def __init__(self, auto_language, text="ok"):
        self.auto_language = auto_language
        self.text = text
        self.calls = []

    def transcribe(self, samples, logical, language, word_timestamps,
                   compression_ratio_threshold=None):
        self.calls.append((logical, language))
        lang = language or self.auto_language
        return AsrResult(
            segments=[AsrSegment(0.0, 1.0, f"{self.text}:{logical}")],
            model_name=f"model-{logical}",
            language=lang,
            language_probability=0.9,
        )


def test_english_unit_keeps_the_fast_decode():
    cfg = load_config()
    engine = FakeEngine(auto_language="en")
    result = _mixed_unit_transcribe(cfg, engine, None, 3.0)
    assert result.model_name == "model-en"
    assert engine.calls == [("en", None)], "no second decode for English units"


def test_tamil_unit_is_redecoded_with_the_fine_tune():
    cfg = load_config()
    engine = FakeEngine(auto_language="ta")
    result = _mixed_unit_transcribe(cfg, engine, None, 3.0)
    assert result.model_name == "model-ta"
    assert engine.calls == [("en", None), ("ta", "ta")]


def test_hindi_unit_is_redecoded_with_the_fine_tune():
    cfg = load_config()
    engine = FakeEngine(auto_language="hi")
    result = _mixed_unit_transcribe(cfg, engine, None, 3.0)
    assert result.model_name == "model-hi"


def test_turbo_per_unit_skips_the_second_decode():
    cfg = load_config()
    engine = FakeEngine(auto_language="ta")
    result = _mixed_unit_transcribe(cfg, engine, None, 3.0, refine=False)
    assert result.model_name == "model-en"
    assert engine.calls == [("en", None)]


def test_extended_language_unit_is_not_forced_into_indic():
    cfg = load_config()
    engine = FakeEngine(auto_language="es")
    result = _mixed_unit_transcribe(cfg, engine, None, 3.0)
    assert result.model_name == "model-en"
    assert len(engine.calls) == 1


def test_empty_fine_tune_output_keeps_the_fast_decode():
    cfg = load_config()
    engine = FakeEngine(auto_language="ta")

    original = engine.transcribe

    def transcribe(samples, logical, language, word_timestamps, compression_ratio_threshold=None):
        result = original(samples, logical, language, word_timestamps, compression_ratio_threshold)
        if logical == "ta":
            result.segments = []
        return result

    engine.transcribe = transcribe
    result = _mixed_unit_transcribe(cfg, engine, None, 3.0)
    assert result.model_name == "model-en"
