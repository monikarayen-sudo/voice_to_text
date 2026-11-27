"""Unit tests for the code-mixed decoding path.

Mixed calls are labelled per VAD region with the cheap LID model, then neighbouring
regions of the same language are merged before decoding, so a two-speaker call costs a
handful of full-window decodes instead of one per turn.
"""

from vtt.asr.base import AsrResult, AsrSegment
from vtt.chunking import Unit
from vtt.config import load_config
from vtt.pipeline import _decode_labeled_unit, _group_mixed_units


class FakeLidEngine:
    """detect_language_full returns the probs for the region's start time."""

    def __init__(self, by_start):
        self.by_start = by_start
        self.calls = []

    def detect_language_full(self, chunk, logical="tiny"):
        # the chunk is a slice of a fake waveform whose value encodes the start time
        start = int(round(float(chunk[0])))
        return "en", 0.9, self.by_start[start]

    def transcribe(self, samples, logical, language, word_timestamps,
                   compression_ratio_threshold=None):
        self.calls.append((logical, language))
        return AsrResult(
            segments=[AsrSegment(0.0, 1.0, f"text-{logical}")],
            model_name=f"model-{logical}",
            language=language or "en",
            language_probability=0.9,
        )


class FakeWave:
    """Minimal stand-in for a waveform: chunk[0] is the start second."""

    def __getitem__(self, sl):
        start = sl.start // 16000
        length = (sl.stop - sl.start) // 16000
        return FakeChunk([float(start)] * max(1, length))


class FakeChunk(list):
    @property
    def size(self):
        return len(self)


def _units(spans):
    return [Unit(index=i, start_s=a, end_s=b) for i, (a, b) in enumerate(spans)]


def test_same_language_regions_are_merged():
    cfg = load_config()
    engine = FakeLidEngine({0: {"en": 0.95}, 3: {"en": 0.91}})
    out = _group_mixed_units(engine, FakeWave(), _units([(0, 3), (3, 6)]), cfg)
    assert len(out) == 1
    assert (out[0].start_s, out[0].end_s) == (0, 6)
    assert out[0].language == "en"


def test_language_change_starts_a_new_group():
    cfg = load_config()
    engine = FakeLidEngine({0: {"en": 0.95}, 3: {"ta": 0.88}})
    out = _group_mixed_units(engine, FakeWave(), _units([(0, 3), (3, 6)]), cfg)
    assert [u.language for u in out] == ["en", "ta"]


def test_grouping_respects_the_window_limit():
    cfg = load_config()
    engine = FakeLidEngine({0: {"en": 0.95}, 20: {"en": 0.95}})
    out = _group_mixed_units(engine, FakeWave(), _units([(0, 20), (20, 40)]), cfg)
    assert len(out) == 2, "a 40 s span must be split at the 28 s window limit"


def test_ambiguous_region_is_left_unlabelled():
    cfg = load_config()
    engine = FakeLidEngine({0: {"en": 0.40, "ta": 0.35}})
    out = _group_mixed_units(engine, FakeWave(), _units([(0, 3)]), cfg)
    assert out[0].language is None


def test_other_languages_are_not_forced_into_the_pair():
    cfg = load_config()
    engine = FakeLidEngine({0: {"te": 0.9, "ta": 0.05}})
    out = _group_mixed_units(engine, FakeWave(), _units([(0, 3)]), cfg)
    assert out[0].language is None


def test_labelled_tamil_uses_the_fine_tune():
    cfg = load_config()
    engine = FakeLidEngine({0: {"ta": 0.95}})
    result = _decode_labeled_unit(cfg, engine, None, "ta", 3.0)
    assert result.model_name == "model-ta"
    assert engine.calls == [("ta", "ta")]


def test_unlabelled_region_uses_auto_detection():
    cfg = load_config()
    engine = FakeLidEngine({0: {"en": 0.4}})
    result = _decode_labeled_unit(cfg, engine, None, None, 3.0)
    # never the LID model: tiny identifies languages, it cannot transcribe
    assert result.model_name == "model-en"
    assert cfg.asr.lid_model not in [c[0] for c in engine.calls]
    assert engine.calls == [("en", None)]
