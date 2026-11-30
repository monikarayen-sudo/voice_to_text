from vtt.asr.base import AsrSegment
from vtt.chunking import Unit
from vtt.merge import collapse_repeats, dedupe_text, merge_units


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


def test_collapse_repeats_removes_duplicated_tail():
    text = "the quick brown fox jumps the quick brown"
    assert collapse_repeats(text) == "the quick brown fox jumps"


def test_collapse_repeats_leaves_normal_text():
    text = "hello world this is a normal sentence"
    assert collapse_repeats(text) == text


def test_collapse_repeats_handles_one_wrong_word():
    # the Tamil fine-tune repeats a sentence with a single differing word
    head = "தொடக்கத்தில் கிழக்கின் பைசண்டன் கலாச்சாரத்தால் ஆடைகளில் பெரிய தாக்கம் ஏற்பட்டது"
    tail = "தொடக்கத்தில் கிழக்கின் பைசண்டைன் கலாச்சாரத்தால் ஆடைகளில் பெரிய தாக்கம் ஏற்பட்டது"
    assert collapse_repeats(f"{head} {tail}") == head


def test_collapse_repeats_keeps_similar_but_different_sentences():
    text = ("the order number is 4729138 and the delivery is tomorrow "
            "the order number is 5140859 and the delivery is friday")
    assert collapse_repeats(text) == text


def test_collapse_repeats_does_not_touch_two_word_repeats():
    # "very very good" is legitimate speech; two copies are not a loop.
    text = "yes yes of course"
    assert collapse_repeats(text) == text


def test_collapse_repeats_collapses_a_single_token_loop():
    # Whisper loops show up as one token repeated; the periodic rules need >= 3 tokens.
    assert collapse_repeats("தேங்க்யூ தேங்க்யூ தேங்க்யூ") == "தேங்க்யூ"
    assert collapse_repeats("பண்ணி பண்ணி பண்ணி பண்ணி அல்லது சொல்லுங்க") == "பண்ணி அல்லது சொல்லுங்க"


def test_collapse_repeats_never_collapses_digit_runs():
    # A PIN read digit by digit must survive verbatim.
    assert collapse_repeats("pin code 6 0 0 0 4") == "pin code 6 0 0 0 4"

