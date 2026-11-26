from vtt.config import Config, load_config


def test_defaults_load():
    cfg = load_config()
    assert cfg.asr.models["en"] == "large-v3-turbo"
    assert "ta" in cfg.languages.priority
    assert cfg.cloud.enabled is False
    assert cfg.is_backstop_eligible("ta")
    assert cfg.is_backstop_eligible("bn")
    assert not cfg.is_backstop_eligible("de")


def test_resolve_model_returns_id_when_not_converted(tmp_path, monkeypatch):
    cfg = load_config()
    cfg.app.data_dir = tmp_path
    assert cfg.resolve_model("ta") == cfg.model_id("ta")
    assert cfg.timestamp_mode("ta") == "vad_region"
    assert cfg.timestamp_mode("en") == "word"


def test_config_is_serialisable():
    cfg = load_config()
    assert "cloud" in cfg.model_dump()
    assert isinstance(cfg.model_dump_json(), str)
