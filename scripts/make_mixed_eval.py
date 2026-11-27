"""Build small code-mixed eval clips from FLEURS sentences.

Takes alternating English + Tamil (or Hindi) utterances, joins them into one WAV
and joins the references in the same order, then writes a manifest for `vtt eval`.

This is *sentence-level* code-switching. Real Tanglish/Hinglish also switches
inside a sentence, so treat these numbers as a proxy for the mixed path, not a
substitute for real code-mixed recordings.

Usage:
    python scripts/make_mixed_eval.py --pairs en:ta --count 5
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from vtt.audio import decode_to_wav, load_waveform, normalize_gain  # noqa: E402

# Alternating speaker turns; each pattern is a list of language codes.
PATTERNS = [
    ["en", "xx", "en"],
    ["xx", "en", "xx"],
    ["en", "xx"],
    ["xx", "en"],
    ["en", "xx", "en", "xx"],
]


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes((pcm * 32767.0).astype(np.int16).tobytes())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", nargs="+", default=["en:ta", "en:hi"],
                        help="mixed pairs, e.g. en:ta en:hi")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--gap", type=float, default=0.35, help="silence between turns")
    parser.add_argument("--audio-dir", type=Path, default=Path("eval/audio"))
    parser.add_argument("--ref-dir", type=Path, default=Path("eval/references"))
    parser.add_argument("--manifest", type=Path, default=Path("eval/manifest_fleurs_mixed.jsonl"))
    parser.add_argument("--cache-dir", type=Path, default=Path("eval/.cache/mixed"))
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    for pair in args.pairs:
        first, second = pair.split(":")
        code = f"{first}+{second}"
        tag = f"{first}_{second}"
        for i in range(args.count):
            pattern = PATTERNS[i % len(PATTERNS)]
            pieces: list[np.ndarray] = []
            texts: list[str] = []
            for j, lang in enumerate(pattern):
                lang_code = first if lang == "en" else second
                idx = (i + j) % 10
                clip = args.audio_dir / f"{lang_code}_{idx:02d}.wav"
                ref = args.ref_dir / f"{lang_code}_{idx:02d}.txt"
                if not clip.exists():
                    raise SystemExit(f"missing {clip}; run scripts/fetch_fleurs.py first")
                # FLEURS ships a mix of PCM and float WAVs; decode_to_wav normalises
                # everything to 16 kHz mono PCM s16le.
                normalized = args.cache_dir / f"{clip.stem}.wav"
                decode_to_wav(clip, normalized)
                # FLEURS clips differ by up to ~40 dB between files. Level each turn so
                # the clip tests code-switching, not a level jump that energy-based VAD
                # (correctly) treats as silence.
                pieces.append(normalize_gain(load_waveform(normalized), target_peak=0.7))
                pieces.append(np.zeros(int(args.gap * 16000), dtype=np.float32))
                texts.append(ref.read_text(encoding="utf-8").strip())

            audio = np.concatenate(pieces[:-1])
            item_id = f"{tag}_{i:02d}"
            wav = args.audio_dir / f"{item_id}.wav"
            write_wav(wav, audio)
            ref_path = args.ref_dir / f"{item_id}.txt"
            ref_path.write_text(" ".join(texts), encoding="utf-8")
            entries.append({
                "id": item_id,
                "path": f"audio/{item_id}.wav",
                "language": code,
                "reference": f"references/{item_id}.txt",
                "condition": "code-mixed (sentence-level)",
                "speakers": 1,
                "duration_s": round(len(audio) / 16000.0, 1),
                "license": "cc-by-4.0",
            })
            print(f"  {item_id}: {wav.name} ({len(audio) / 16000.0:.1f}s)")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(entries)} items -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
