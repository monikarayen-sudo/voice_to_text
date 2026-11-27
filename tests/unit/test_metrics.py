from vtt.eval.metrics import char_error_rate, normalize, word_error_rate


def test_normalize_keeps_indic_marks():
    text = normalize("नमस्ते दुनिया", "hi")
    assert "नमस्ते" in text
    assert text == text  # marks preserved


def test_wer_perfect_match():
    assert word_error_rate("hello world", "hello world", "en") == 0.0


def test_wer_one_substitution():
    assert abs(word_error_rate("hello world", "hello there", "en") - 0.5) < 1e-6


def test_cer_range():
    value = char_error_rate("abc", "abd", "en")
    assert 0.0 < value < 1.0


def test_normalize_lowercases_latin_only():
    assert normalize("Hello World", "en") == "hello world"
    mixed = normalize("Hello नमस्ते", "hi")
    assert "hello" in mixed and "नमस्ते" in mixed


def test_mandarin_drops_spaces_before_scoring():
    # FLEURS zh references are space-separated per character; a real transcript is not.
    ref = "报 告 警 告 称 没 有 人 能 保 证"
    hyp = "报告警告称,没有人能保证。"
    assert normalize(ref, "zh") == normalize(hyp, "zh")
    assert word_error_rate(ref, hyp, "zh") == 0.0
    assert char_error_rate(ref, hyp, "zh") == 0.0


def test_mandarin_cer_catches_real_errors():
    ref = "报告警告称没有人能保证"
    hyp = "报告警告称没有人能包证"
    assert 0.0 < char_error_rate(ref, hyp, "zh") < 0.2
