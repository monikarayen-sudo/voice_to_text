from vtt.asr.base import AsrSegment
from vtt.chunking import Unit
from vtt.merge import dedupe_text, merge_units


def test_offset_and_monotonic():
    units = [
        (Unit(0, 0.0, 5.0), [AsrSegment(0.0, 2.0, "hello world")]),
        (Unit(1, 5.5, 10.0, overlap_prev_s=0.5), [AsrSegment(0.5, 3.0, "second part")]),
    ]
    segs = merge_units(units)
    assert [s.idx for s in segs] == [1, 2]
    assert segs[0].start_s == 0.0
    assert segs[1].start_s == 6.0
    for a, b in zip(segs, segs[1:], strict=False):
        assert a.end_s <= b.start_s + 1e-6


def test_dedupe_removes_repeated_prefix():
    assert dedupe_text("the quick brown fox", "brown fox jumps") == "jumps"
    assert dedupe_text("hello there", "there friend") == "friend"
    assert dedupe_text("hello", "totally different") == "totally different"


def test_empty_segments_skipped():
    units = [(Unit(0, 0.0, 5.0), [AsrSegment(0.0, 1.0, "   ")])]
    assert merge_units(units) == []
