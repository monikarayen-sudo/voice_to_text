from vtt.numerals import normalize_spoken_digits


def test_tamil_id_run_becomes_numerals():
    text = "ஆர்டர் எண் நான்கு ஏழு இரண்டு ஒன்பது ஒன்று மூன்று எட்டு."
    out, n = normalize_spoken_digits(text, "ta")
    assert "4729138" in out
    assert n == 1


def test_hindi_id_run_becomes_numerals():
    text = "ऑर्डर आईडी चार सात दो नौ एक तीन आठ है"
    out, n = normalize_spoken_digits(text, "hi")
    assert "4729138" in out


def test_phone_number_run():
    text = "मेरा नंबर नौ नौ सात छह पांच चार तीन दो एक शून्य है"
    out, _ = normalize_spoken_digits(text, "hi")
    assert "9976543210" in out


def test_amount_in_words_is_not_collapsed():
    # 1499 as prose must stay prose - it is not an identifier
    text = "ஆயிரத்து நானூற்று தொண்ணூற்று ஒன்பது ரூபாய்"
    out, n = normalize_spoken_digits(text, "ta")
    assert out == text
    assert n == 0


def test_short_run_of_two_is_left_alone():
    text = "ஒன்று இரண்டு"
    out, n = normalize_spoken_digits(text, "ta")
    assert n == 0
    assert "12" not in out


def test_colloquial_tamil_digits():
    text = "ரெண்டு மூணு நாலு அஞ்சு"
    out, _ = normalize_spoken_digits(text, "ta")
    assert "2345" in out


def test_native_numerals_converted():
    out, _ = normalize_spoken_digits("ऑर्डर ४७२९१३८", "hi")
    assert "4729138" in out
    out, _ = normalize_spoken_digits("ஆர்டர் ௪௭௨௯", "ta")
    assert "4729" in out


def test_punctuation_does_not_break_the_run():
    text = "நான்கு, ஏழு, இரண்டு, ஒன்பது"
    out, _ = normalize_spoken_digits(text, "ta")
    assert "4729" in out


def test_english_is_untouched():
    text = "four seven two nine"
    out, n = normalize_spoken_digits(text, "en")
    assert out == text and n == 0
