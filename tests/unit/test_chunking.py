from vtt.chunking import build_units
from vtt.vad import SpeechRegion


def test_word_mode_groups_regions_up_to_max():
    regions = [SpeechRegion(i, i * 10.0, i * 10.0 + 8.0) for i in range(4)]
    units = build_units(regions, "word", max_seconds=28.0, overlap_seconds=0.5)
    assert len(units) >= 1
    for u in units:
        assert u.end_s - u.start_s <= 28.0 + 1e-6


def test_vad_region_mode_one_unit_per_region():
    regions = [SpeechRegion(0, 0.0, 3.0), SpeechRegion(1, 5.0, 8.0)]
    units = build_units(regions, "vad_region", max_seconds=28.0)
    assert len(units) == 2
    assert units[0].start_s == 0.0 and units[0].end_s == 3.0


def test_long_region_is_split_with_overlap():
    regions = [SpeechRegion(0, 0.0, 70.0)]
    units = build_units(regions, "word", max_seconds=28.0, overlap_seconds=0.5)
    assert len(units) >= 3
    assert units[0].overlap_prev_s == 0.0
    assert units[1].overlap_prev_s == 0.5


def test_adjacent_regions_merged_in_vad_mode():
    regions = [SpeechRegion(0, 0.0, 2.0), SpeechRegion(1, 2.1, 4.0)]
    units = build_units(regions, "vad_region", max_seconds=28.0)
    assert len(units) == 1
    assert units[0].end_s == 4.0


def test_per_region_keeps_code_mixed_turns_separate():
    # two speaker turns 1 s apart would normally merge into a single 28 s unit
    regions = [SpeechRegion(0, 1.0, 5.8), SpeechRegion(1, 7.4, 17.9)]
    merged = build_units(regions, "word", max_seconds=28.0)
    assert len(merged) == 1
    split = build_units(regions, "word", max_seconds=28.0, per_region=True)
    assert len(split) == 2
    assert (split[0].start_s, split[0].end_s) == (1.0, 5.8)
    assert (split[1].start_s, split[1].end_s) == (7.4, 17.9)


def test_merge_cap_limits_glued_turns_but_not_a_single_monolingual_region():
    # three short turns 1 s apart: glueing them exceeds the merge cap, so they split
    regions = [SpeechRegion(i, i * 5.0, i * 5.0 + 4.0) for i in range(3)]
    glued = build_units(regions, "vad_region", max_seconds=28.0)
    capped = build_units(regions, "vad_region", max_seconds=28.0, merge_seconds=10.0)
    assert len(capped) > len(glued) or max(u.duration_s for u in capped) <= 10.0
    # A single monolingual region keeps max_seconds: capping it at 10 s cost read-speech
    # Hindi 11 points of WER (22.4% vs 11.0%), because ordinary long sentences were cut.
    single = build_units([SpeechRegion(0, 0.0, 21.0)], "vad_region",
                         max_seconds=28.0, merge_seconds=10.0)
    assert len(single) == 1
    assert single[0].duration_s == 21.0


def test_per_region_caps_a_long_region_at_the_merge_cap():
    # Evidence (Tanglish call, 30 Nov): a 51 s mixed region decoded whole dropped the
    # agent's instructions; the same audio in 10 s pieces kept them.
    units = build_units([SpeechRegion(0, 0.0, 51.0)], "vad_region",
                        max_seconds=28.0, per_region=True, merge_seconds=10.0)
    assert len(units) >= 5
    assert all(u.duration_s <= 10.0 + 1e-6 for u in units)


def test_per_region_still_splits_over_long_regions():
    regions = [SpeechRegion(0, 0.0, 70.0)]
    units = build_units(regions, "word", max_seconds=28.0, per_region=True)
    assert len(units) >= 3
    for u in units:
        assert u.duration_s <= 28.0 + 1e-6
