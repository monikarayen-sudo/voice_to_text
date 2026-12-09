from vtt.confidence import annotate_segment, file_confidence
from vtt.config import load_config
from vtt.models import Segment, Word


def test_segment_confidence_from_word_probs():
    cfg = load_config()
    seg = Segment(idx=1, start_s=0, end_s=1, text="hi", words=[
        Word(w="hi", start_s=0, end_s=1, p=0.9),
    ])
    annotate_segment(seg, cfg)
    assert seg.confidence == 0.9
    assert "low_confidence" not in seg.flags


def test_low_avg_logprob_flags_segment():
    cfg = load_config()
    seg = Segment(idx=1, start_s=0, end_s=1, text="x", avg_logprob=-2.0)
    annotate_segment(seg, cfg)
    assert "low_confidence" in seg.flags


def test_high_compression_flags_hallucination():
    cfg = load_config()
    seg = Segment(idx=1, start_s=0, end_s=1, text="x", compression_ratio=5.0)
    annotate_segment(seg, cfg)
    assert "possible_hallucination" in seg.flags


def test_nonlatin_compression_uses_higher_threshold():
    cfg = load_config()
    # 2.57 would flag for Latin but must NOT flag for Tamil
    seg = Segment(idx=1, start_s=0, end_s=1, text="x", compression_ratio=2.57)
    annotate_segment(seg, cfg, language="ta")
    assert "possible_hallucination" not in seg.flags
    seg2 = Segment(idx=1, start_s=0, end_s=1, text="x", compression_ratio=2.57)
    annotate_segment(seg2, cfg, language="en")
    assert "possible_hallucination" in seg2.flags


def test_file_confidence_band():
    segs = [Segment(idx=1, start_s=0, end_s=1, text="a", confidence=0.9),
            Segment(idx=2, start_s=1, end_s=2, text="b", confidence=0.9)]
    score, band = file_confidence(segs)
    assert score == 0.9 and band == "high"


def test_unscored_file_is_unknown_not_zero():
    segs = [Segment(idx=1, start_s=0, end_s=1, text="cloud text")]
    assert file_confidence(segs) == (None, "unknown")
