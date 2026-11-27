import numpy as np

from vtt.audio import normalize_gain


def test_quiet_signal_is_raised():
    quiet = (np.random.default_rng(0).standard_normal(16000) * 0.005).astype(np.float32)
    out = normalize_gain(quiet)
    assert np.max(np.abs(out)) > 0.5
    # shape of the signal is preserved (pure gain), not clipped into distortion
    assert np.allclose(out / np.max(np.abs(out)), quiet / np.max(np.abs(quiet)), atol=1e-5)


def test_loud_signal_is_not_attenuated():
    loud = (np.random.default_rng(1).standard_normal(16000) * 0.4).astype(np.float32)
    out = normalize_gain(loud)
    assert out is loud


def test_silence_is_left_alone():
    silence = np.zeros(1600, dtype=np.float32)
    assert normalize_gain(silence) is silence


def test_gain_is_capped():
    almost_silent = np.full(100, 1e-5, dtype=np.float32)
    out = normalize_gain(almost_silent, target_peak=0.9, max_gain_db=40.0)
    # 40 dB cap = 100x, so we do not amplify dither/DC to full scale
    assert np.max(np.abs(out)) <= 0.9 + 1e-3
    assert np.max(np.abs(out)) <= 1e-5 * 100 * 1.001
