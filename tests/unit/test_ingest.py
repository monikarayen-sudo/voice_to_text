import pytest

from vtt.config import load_config
from vtt.ingest import IngestError, validate


def _write_wav(path, seconds=1.0, sr=16000):
    import wave

    import numpy as np

    samples = (0.1 * np.sin(np.linspace(0, 100, int(sr * seconds))) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_unsupported_extension(tmp_path):
    cfg = load_config()
    bad = tmp_path / "note.txt"
    bad.write_text("x")
    with pytest.raises(IngestError) as exc:
        validate(bad, cfg)
    assert exc.value.error_type == "unsupported_format"


def test_empty_file(tmp_path):
    cfg = load_config()
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(IngestError) as exc:
        validate(empty, cfg)
    assert exc.value.error_type == "empty_file"


def test_valid_wav_probes(tmp_path):
    cfg = load_config()
    wav = tmp_path / "ok.wav"
    _write_wav(wav)
    result = validate(wav, cfg)
    assert result.duration_s > 0.5


def test_corrupt_file(tmp_path):
    cfg = load_config()
    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"not audio")
    with pytest.raises(IngestError):
        validate(bad, cfg)
