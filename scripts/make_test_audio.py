"""Generate small synthetic WAV files to smoke-test decode/VAD/report (not ASR quality).

Usage:
    python scripts/make_test_audio.py --seconds 8 --out tests/fixtures
"""

from __future__ import annotations

import argparse
import math
import wave
from pathlib import Path

import numpy as np


def tone_with_silence(seconds: float, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    sig = 0.2 * np.sin(2 * math.pi * 220 * t)
    # silence in the middle third so VAD has something to find
    n = len(sig)
    sig[n // 3: 2 * n // 3] = 0.0
    return (sig * 32767).astype(np.int16)


def write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--corrupt", action="store_true", help="Also write a corrupt file for error tests.")
    args = parser.parse_args()

    samples = tone_with_silence(args.seconds)
    write_wav(args.out / "sample.wav", samples)
    write_wav(args.out / "sample2.wav", tone_with_silence(max(1.0, args.seconds / 2)))
    if args.corrupt:
        (args.out / "corrupt.wav").write_bytes(b"not really a wav")
    print(f"wrote fixtures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
