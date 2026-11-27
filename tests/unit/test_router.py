from vtt.asr.router import route
from vtt.config import load_config


def test_priority_languages_use_dedicated_models():
    cfg = load_config()
    en = route("en", False, cfg)
    assert (en.logical, en.model_key, en.language_hint) == ("en", "en", "en")
    ta = route("ta", False, cfg)
    assert (ta.logical, ta.model_key, ta.language_hint) == ("ta", "ta", "ta")
    assert ta.timestamp_mode == "vad_region"


def test_extended_languages_use_base_model_with_their_own_hint():
    cfg = load_config()
    for code in ("es", "fr", "de", "pt", "it", "ar", "zh"):
        r = route(code, False, cfg)
        assert r.logical == "base"
        assert r.model_key == "base"
        assert r.language_hint == code


def test_unsupported_language_never_forces_english():
    cfg = load_config()
    r = route("ru", False, cfg)
    assert r.model_key == "base"
    assert r.language_hint is None


def test_mixed_is_detected_even_when_english_dominates():
    cfg = load_config()
    # primary detection is English, but Tamil covers >= 30% of the speech
    r = route("en", True, cfg, ["en", "ta"])
    assert r.logical == "en+ta"
    # default strategy: per-unit routing, base model as the ambiguous-unit fallback
    assert r.model_key == "base"
    assert r.language_hint is None
    assert r.timestamp_mode == "vad_region"

    r = route("en", True, cfg, ["en", "hi"])
    assert r.logical == "en_hi"
    assert r.language_hint is None


def test_mixed_base_per_chunk_strategy():
    cfg = load_config()
    cfg.asr.mixed_strategy = "base_per_chunk"
    r = route("ta", True, cfg, ["ta", "en"])
    assert (r.logical, r.model_key, r.language_hint) == ("en+ta", "base", None)


def test_mixed_indic_strategy_forces_the_fine_tune():
    cfg = load_config()
    cfg.asr.mixed_strategy = "indic_model"
    r = route("ta", True, cfg, ["ta", "en"])
    assert (r.logical, r.model_key, r.language_hint) == ("en+ta", "ta", "ta")
    r = route("hi", True, cfg, ["hi", "en"])
    assert (r.logical, r.model_key, r.language_hint) == ("en_hi", "hi", "hi")


def test_explicit_mixed_code_routes_without_the_flag():
    cfg = load_config()
    r = route("en+ta", False, cfg)
    assert r.logical == "en+ta"
    assert r.model_key == "base"
