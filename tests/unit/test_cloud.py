"""Cloud backstop orchestration: per-unit send, adoption, cost, all-or-nothing."""

import numpy as np

from vtt.asr.base import AsrError, AsrResult, AsrSegment
from vtt.asr.sarvam_cloud import SarvamBackend, _language_code, _parse_response
from vtt.chunking import Unit
from vtt.cloud import try_backstop
from vtt.config import load_config


class FakeBackend:
    def __init__(self, name="fake", result=None, fail_on=(), price=0.006, **caps):
        self.name = name
        self.model_name = f"{name}:v1"
        self.price_per_minute_usd = price
        self.result = result
        self.fail_on = set(fail_on)
        self.calls: list[tuple[float, str | None]] = []
        self._eligible = caps.get("eligible", True)
        self._supports = caps.get("supports", True)
        self._configured = caps.get("configured", True)

    def eligible(self, language):
        return self._eligible

    def supports(self, language):
        return self._supports

    def configured(self):
        return self._configured

    def transcribe_bytes(self, data, filename, language):
        self.calls.append((len(data), language))
        if len(self.calls) in self.fail_on:
            raise AsrError("provider exploded")
        return self.result or AsrResult(
            segments=[AsrSegment(0.0, 2.0, f"unit {len(self.calls)}")],
            model_name=self.model_name,
        )


def _wave(seconds=30.0):
    return np.zeros(int(16000 * seconds), dtype=np.float32)


def _units(*spans):
    return [Unit(i, start, end) for i, (start, end) in enumerate(spans)]


def test_unit_offsets_and_monotonic_times():
    backend = FakeBackend()
    outcome = try_backstop(
        load_config(), _wave(), _units((10.0, 15.0), (20.0, 25.0)), "ta", 30.0,
        backends=[backend],
    )
    assert outcome.used
    assert [s.start_s for s in outcome.segments] == [10.0, 20.0]
    assert [s.text for s in outcome.segments] == ["unit 1", "unit 2"]
    for a, b in zip(outcome.segments, outcome.segments[1:], strict=False):
        assert a.end_s <= b.start_s


def test_cost_is_audio_minutes_times_price():
    backend = FakeBackend(price=0.006)
    outcome = try_backstop(
        load_config(), _wave(60.0), _units((0.0, 15.0), (30.0, 45.0)), "ta", 60.0,
        backends=[backend],
    )
    assert outcome.used
    assert outcome.minutes == 0.5
    assert outcome.cost_usd == 0.003
    assert outcome.price_per_minute_usd == 0.006


def test_one_failed_unit_discards_the_provider_entirely():
    """A hole in the transcript is silent to the reader; keep local text instead."""
    backend = FakeBackend(fail_on={2})
    outcome = try_backstop(
        load_config(), _wave(), _units((0.0, 5.0), (10.0, 15.0)), "ta", 20.0,
        backends=[backend],
    )
    assert not outcome.used
    assert outcome.segments == []
    assert outcome.units_failed == 1
    assert "failed" in outcome.note


def test_falls_through_to_the_next_provider():
    first = FakeBackend(name="first", fail_on={1})
    second = FakeBackend(name="second")
    outcome = try_backstop(
        load_config(), _wave(), _units((0.0, 5.0)), "ta", 10.0,
        backends=[first, second],
    )
    assert outcome.used
    assert outcome.provider == "second"
    assert len(second.calls) == 1


def test_ineligible_provider_is_skipped_without_a_request():
    backend = FakeBackend(eligible=False)
    outcome = try_backstop(
        load_config(), _wave(), _units((0.0, 5.0)), "de", 10.0, backends=[backend]
    )
    assert not outcome.used
    assert backend.calls == []
    assert "eligible" in outcome.note


def test_unconfigured_provider_is_skipped_without_a_request():
    backend = FakeBackend(configured=False)
    outcome = try_backstop(
        load_config(), _wave(), _units((0.0, 5.0)), "ta", 10.0, backends=[backend]
    )
    assert not outcome.used
    assert backend.calls == []
    assert "configured" in outcome.note


def test_oversized_unit_is_refused_rather_than_sent():
    backend = FakeBackend()
    outcome = try_backstop(
        load_config(), _wave(60.0), _units((0.0, 45.0)), "ta", 60.0, backends=[backend]
    )
    assert not outcome.used
    assert backend.calls == []
    assert outcome.units_failed == 1


def test_no_units_is_not_an_error():
    outcome = try_backstop(load_config(), _wave(), [], "ta", 1.0, backends=[FakeBackend()])
    assert not outcome.used
    assert "no speech units" in outcome.note


def test_provider_timestamps_are_clamped_to_the_unit():
    backend = FakeBackend(
        result=AsrResult(
            segments=[AsrSegment(-1.0, 99.0, "over the edge")],
            model_name="fake:v1",
        )
    )
    outcome = try_backstop(
        load_config(), _wave(), _units((10.0, 15.0)), "ta", 30.0, backends=[backend]
    )
    assert outcome.used
    seg = outcome.segments[0]
    assert seg.start_s == 10.0
    assert seg.end_s == 15.0


def test_sarvam_language_code_prefers_the_indic_member():
    assert _language_code("en+ta") == "ta-IN"
    assert _language_code("ta") == "ta-IN"
    assert _language_code("en") == "en-IN"
    assert _language_code("de") is None


def test_sarvam_mode_depends_on_mixedness():
    backend = SarvamBackend(load_config())
    assert backend.mode_for("ta") == "transcribe"
    assert backend.mode_for("hi") == "transcribe"
    assert backend.mode_for("en") == "transcribe"
    assert backend.mode_for("en+ta") == "codemix"
    assert backend.mode_for("en+hi") == "codemix"


def test_sarvam_response_parses_segment_granularity():
    result = _parse_response(
        {
            "transcript": "வணக்கம்",
            "language_code": "ta-IN",
            "segments": [
                {"text": "வணக்கம்", "start": 0.0, "end": 1.2},
                {"text": "நன்றி", "start": 1.2, "end": 2.0},
            ],
        },
        "ta",
    )
    assert [s.text for s in result.segments] == ["வணக்கம்", "நன்றி"]
    assert result.segments[1].start_s == 1.2
    assert result.language == "ta"


def test_sarvam_response_groups_word_timings():
    result = _parse_response(
        {
            "words": [
                {"text": "hello", "start": 0.0, "end": 0.4},
                {"text": "there", "start": 0.4, "end": 0.8},
            ]
        },
        "en",
    )
    assert len(result.segments) == 1
    assert result.segments[0].text == "hello there"


def test_sarvam_bare_transcript_still_produces_a_segment():
    result = _parse_response({"transcript": "one line only"}, "ta")
    assert len(result.segments) == 1
    assert result.segments[0].text == "one line only"
    assert result.segments[0].end_s == 0.0
