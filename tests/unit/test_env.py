"""`.env` loading: present keys are applied, real environment wins."""

import os

import vtt.env as envmod


def test_env_file_is_loaded(tmp_path, monkeypatch):
    envmod._LOADED = False
    path = tmp_path / ".env"
    path.write_text("VTT_TEST_KEY=from_file\n", encoding="utf-8")
    monkeypatch.delenv("VTT_TEST_KEY", raising=False)
    try:
        envmod.load_env(path)
        assert os.environ["VTT_TEST_KEY"] == "from_file"
    finally:
        os.environ.pop("VTT_TEST_KEY", None)


def test_real_environment_wins(tmp_path, monkeypatch):
    envmod._LOADED = False
    path = tmp_path / ".env"
    path.write_text("VTT_TEST_KEY=from_file\n", encoding="utf-8")
    monkeypatch.setenv("VTT_TEST_KEY", "from_shell")
    envmod.load_env(path)
    assert os.environ["VTT_TEST_KEY"] == "from_shell"


def test_missing_file_is_harmless(tmp_path):
    envmod._LOADED = False
    envmod.load_env(tmp_path / "absent.env")  # must not raise
