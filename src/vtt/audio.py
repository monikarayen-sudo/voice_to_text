"""Audio: PyAV decode to 16 kHz mono WAV (no system ffmpeg required)."""

from __future__ import annotations

from pathlib import Path

TARGET_SR = 16000


class DecodeError(Exception):
    pass


def decode_to_wav(src: Path, dest: Path, target_sr: int = TARGET_SR) -> Path:
    """Decode any supported container's audio to 16 kHz mono PCM s16le WAV."""
    import wave

    import av
    import numpy as np

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with av.open(str(src)) as container:
            if not container.streams.audio:
                raise DecodeError("no audio stream")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="s16", layout="mono", rate=target_sr)
            chunks: list[bytes] = []
            for frame in container.decode(stream):
                for rframe in resampler.resample(frame):
                    arr = rframe.to_ndarray()
                    chunks.append(np.asarray(arr, dtype=np.int16).reshape(-1).tobytes())
            for rframe in resampler.resample(None):
                arr = rframe.to_ndarray()
                chunks.append(np.asarray(arr, dtype=np.int16).reshape(-1).tobytes())
    except DecodeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DecodeError(f"decode failed: {exc}") from exc

    pcm = b"".join(chunks)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sr)
        wf.writeframes(pcm)
    return dest


def load_waveform(wav_path: Path, target_sr: int = TARGET_SR):
    """Load a 16 kHz mono WAV as float32 numpy in [-1, 1]."""
    import wave

    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getframerate() != target_sr:
            raise DecodeError(f"expected {target_sr} Hz, got {wf.getframerate()}")
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    return pcm / 32768.0


def normalize_gain(samples, target_peak: float = 0.9, max_gain_db: float = 40.0):
    """Raise a quiet recording to a usable level.

    Whisper normalises its input internally, so a very quiet file still transcribes,
    but Silero VAD works on absolute energy: quiet dictaphone/phone audio makes it
    report silence and drop whole sentences. A single global gain leaves the speech
    unchanged apart from level. Loud files are returned untouched (never attenuated).
    """
    import numpy as np

    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak <= 1e-6:
        return samples
    max_gain = 10 ** (max_gain_db / 20.0)
    gain = min(target_peak / peak, max_gain)
    if gain <= 1.0:
        return samples
    return (samples * gain).astype(np.float32)


def wav_duration(wav_path: Path) -> float:
    import wave

    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())
