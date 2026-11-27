"""Day-one benchmark: load time, RTF and peak RAM per logical model.

Usage:
    python scripts/benchmark.py --audio path/to/clip.wav --seconds 300 --logicals en ta hi base
    python scripts/benchmark.py --logicals en base        # synthetic clip if no --audio

RTF = processing seconds / audio seconds. Target: RTF <= 0.75 (stretch 0.5).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from vtt.config import load_config  # noqa: E402
from vtt.storage import ensure_dirs  # noqa: E402

LANG_HINTS = {"en": "en", "ta": "ta", "hi": "hi", "base": None, "en_hi": None,
              "es": "es", "fr": "fr", "de": "de", "pt": "pt", "it": "it", "ar": "ar", "zh": "zh"}
WORD_TS = {"en": True, "ta": False, "hi": False, "base": True, "en_hi": True}
# script-aware decoder fallback threshold (see vtt.confidence.compression_threshold)
CRT = {"ta": 3.0, "hi": 3.0, "ar": 3.0, "zh": 3.0}


def load_audio(path: Path | None, seconds: float, sr: int = 16000) -> np.ndarray:
    if path:
        from vtt.audio import decode_to_wav, load_waveform

        tmp = Path("data/work/_bench.wav")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        decode_to_wav(path, tmp)
        wav = load_waveform(tmp)
    else:
        rng = np.random.default_rng(0)
        wav = (0.05 * rng.standard_normal(int(sr * seconds))).astype(np.float32)
    return wav[: int(sr * seconds)]


def peak_rss_gb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 ** 3)
    except Exception:  # noqa: BLE001
        return float("nan")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--seconds", type=float, default=300.0)
    parser.add_argument("--logicals", nargs="*", default=["en", "ta", "hi", "base"])
    parser.add_argument("--beam", type=int, default=None, help="Override beam size.")
    args = parser.parse_args()

    cfg = load_config()
    ensure_dirs(cfg)
    wav = load_audio(args.audio, args.seconds)
    audio_s = len(wav) / 16000.0

    from faster_whisper import WhisperModel

    print(f"{'logical':8} {'model':40} {'load_s':>8} {'proc_s':>8} {'rtf':>6} {'ram_gb':>7} {'segs':>5}")
    print("-" * 92)
    for logical in args.logicals:
        model_id = cfg.resolve_model(logical)
        t0 = time.perf_counter()
        try:
            model = WhisperModel(model_id, device=cfg.asr.device, compute_type=cfg.asr.compute_type,
                                 cpu_threads=cfg.asr.cpu_threads, num_workers=1)
        except Exception as exc:  # noqa: BLE001
            print(f"{logical:8} {model_id:40} LOAD FAILED: {exc}")
            continue
        load_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        segments, _info = model.transcribe(
            wav, language=LANG_HINTS.get(logical), word_timestamps=WORD_TS.get(logical, True),
            beam_size=args.beam if args.beam else cfg.asr.beam_size, vad_filter=False,
            compression_ratio_threshold=CRT.get(logical, cfg.asr.compression_ratio_threshold),
        )
        segs = list(segments)
        proc_s = time.perf_counter() - t1
        rtf = proc_s / audio_s if audio_s else float("nan")
        print(f"{logical:8} {model_id:40} {load_s:8.1f} {proc_s:8.1f} {rtf:6.2f} "
              f"{peak_rss_gb():7.2f} {len(segs):5d}")
        del model
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
