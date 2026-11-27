"""Mixed-call detection: region labels decide mixedness, pooled audio decides the script."""

import numpy as np

from vtt.asr.base import AsrResult, AsrSegment
from vtt.config import load_config
from vtt.lid import LidResult
from vtt.pipeline import _detect_mixed, _pooled_indic_language
from vtt.vad import SpeechRegion

SR = 16000
EN, TA, HI = 1.0, 2.0, 3.0


class RegionEngine:
    """Language probs follow the marker value inside the audio chunk."""

    def __init__(self, strong_language="ta"):
        self.strong_language = strong_language
        self.calls = []

    def detect_language_full(self, chunk, logical="tiny"):
        self.calls.append((logical, len(chunk)))
        marker = float(chunk[len(chunk) // 2])
        if logical == "tiny":
            probs = {EN: {"en": 0.95, "ta": 0.02, "hi": 0.02},
                     TA: {"ta": 0.6, "hi": 0.2, "en": 0.02},
                     HI: {"hi": 0.93, "ta": 0.01, "en": 0.01}}[marker]
        else:  # strong model: decisive on the pooled Indic audio
            probs = {"ta": {"ta": 0.97, "hi": 0.0, "en": 0.0},
                     "hi": {"hi": 0.96, "ta": 0.0, "en": 0.0}}[self.strong_language]
        best = max(probs, key=probs.get)
        return best, probs[best], probs

    def transcribe(self, samples, logical, language, word_timestamps,
                   compression_ratio_threshold=None):
        return AsrResult(segments=[AsrSegment(0.0, 1.0, "x")], model_name="x",
                         language=language or "en", language_probability=0.9)


def _wave(marks):
    """Build a waveform from [(duration_s, marker)] pieces."""
    out = []
    for dur, marker in marks:
        out.append(np.full(int(dur * SR), marker, dtype=np.float32))
    return np.concatenate(out)


def _regions(spans):
    return [SpeechRegion(i, a, b) for i, (a, b) in enumerate(spans)]


def _lid(code="en"):
    return LidResult(code=code, name="English", confidence=0.9, detected=[code])


def test_english_then_tamil_is_mixed():
    cfg = load_config()
    engine = RegionEngine(strong_language="ta")
    wave = _wave([(5, EN), (5, TA)])
    regions = _regions([(0, 5), (5, 10)])
    assert _detect_mixed(engine, wave, regions, _lid(), cfg) == ["en", "ta"]


def test_english_then_hindi_is_mixed():
    cfg = load_config()
    engine = RegionEngine(strong_language="hi")
    wave = _wave([(5, EN), (5, HI)])
    regions = _regions([(0, 5), (5, 10)])
    assert _detect_mixed(engine, wave, regions, _lid(), cfg) == ["en", "hi"]


def test_monolingual_english_is_not_mixed():
    cfg = load_config()
    engine = RegionEngine()
    wave = _wave([(5, EN), (5, EN)])
    regions = _regions([(0, 5), (5, 10)])
    assert _detect_mixed(engine, wave, regions, _lid(), cfg) is None


def test_monolingual_hindi_is_not_mixed():
    cfg = load_config()
    engine = RegionEngine()
    wave = _wave([(5, HI), (5, HI)])
    regions = _regions([(0, 5), (5, 10)])
    assert _detect_mixed(engine, wave, regions, _lid("hi"), cfg) is None


def test_tiny_share_of_the_other_language_is_not_mixed():
    cfg = load_config()
    engine = RegionEngine()
    # 1 s of Tamil out of 10 s is below the 20% bar
    wave = _wave([(1, TA), (9, EN)])
    regions = _regions([(0, 1), (1, 10)])
    assert _detect_mixed(engine, wave, regions, _lid(), cfg) is None


def test_pooled_indic_language_uses_the_strong_model():
    cfg = load_config()
    engine = RegionEngine(strong_language="hi")
    pooled = np.full(SR * 3, HI, dtype=np.float32)
    assert _pooled_indic_language(engine, [pooled], _lid("en"), cfg) == "hi"
    assert any(logical == cfg.asr.lid_strong_model for logical, _ in engine.calls)
