"""Entity recall: does the transcript keep the order ID / phone number / amount?"""

from vtt.eval.metrics import entity_recall


def test_spoken_digit_groups_match_compact_digits():
    # callers read IDs digit by digit; the ASR may join or separate them
    hyp = "the order ID is 4729138 and the pin code is 600042"
    assert entity_recall(["4 7 2 9 1 3 8", "600042"], hyp, "en") == 1.0


def test_missing_entity_is_counted_as_missed():
    hyp = "the order ID is 4729138"
    assert entity_recall(["4729138", "600042"], hyp, "en") == 0.5


def test_transposed_digit_is_a_miss():
    # a single wrong digit makes the ID useless to the agent
    hyp = "the order ID is 4729139"
    assert entity_recall(["4729138"], hyp, "en") == 0.0


def test_non_numeric_entities_match_text():
    hyp = "the return reference is RD552014"
    assert entity_recall(["RD552014"], hyp, "en") == 1.0


def test_no_entities_returns_none():
    assert entity_recall([], "anything", "en") is None


def test_tamil_digits_are_scored():
    hyp = "ஆர்டர் எண் 4 7 2 9 1 3 8 மற்றும் பின்கோடு 6 0 0 0 4 2"
    assert entity_recall(["4729138", "600042"], hyp, "ta") == 1.0
