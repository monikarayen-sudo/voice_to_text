"""Ingest: validate, probe (PyAV), hash and copy inputs into the data store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .storage import new_id, sha256_file, unique_path

ALLOWED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".mp4", ".ogg", ".flac"}


class IngestError(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type
        self.message = message


@dataclass
class ProbeResult:
    container: str
    audio_codec: str
    sample_rate: int
    channels: int
    duration_s: float


def probe(path: Path) -> ProbeResult:
    """Probe a media file with PyAV. Raises IngestError on unusable input."""
    import av

    try:
        container = av.open(str(path))
    except Exception as exc:  # noqa: BLE001 - surface any decode failure uniformly
        raise IngestError("corrupt_file", f"could not open media: {exc}") from exc

    try:
        if not container.streams.audio:
            raise IngestError("no_audio_stream", "file has no audio stream")
        stream = container.streams.audio[0]
        duration = 0.0
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = float(container.duration) / float(av.time_base)
        codec = getattr(stream.codec_context, "name", None) or "unknown"
        sample_rate = int(stream.codec_context.sample_rate or 0)
        channels = int(stream.codec_context.channels or 0)
        fmt = (container.format.name or "unknown").split(",")[0]
        return ProbeResult(
            container=fmt,
            audio_codec=codec,
            sample_rate=sample_rate,
            channels=channels,
            duration_s=duration,
        )
    finally:
        container.close()


def validate(path: Path, cfg: Config) -> ProbeResult:
    """Validate extension and probed contents; raise IngestError if unusable."""
    if not path.exists() or not path.is_file():
        raise IngestError("not_found", f"file not found: {path}")
    if path.stat().st_size == 0:
        raise IngestError("empty_file", "file is zero bytes")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise IngestError("unsupported_format", f"unsupported extension {path.suffix!r}; allowed: {allowed}")

    result = probe(path)
    if result.duration_s <= 0:
        raise IngestError("zero_duration", "file has zero duration")
    max_s = cfg.app.max_file_hours * 3600
    if result.duration_s > max_s:
        raise IngestError(
            "too_long", f"duration {result.duration_s:.0f}s exceeds max {max_s:.0f}s"
        )
    return result


def store_upload(path: Path, job_id: str, cfg: Config) -> Path:
    """Copy the input into data/uploads/{job_id}/ under a UUID name."""
    dest_dir = cfg.data_dir / "uploads" / job_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = unique_path(dest_dir / f"{new_id('u')}{path.suffix.lower()}")
    dest.write_bytes(path.read_bytes())
    return dest


def fingerprint(path: Path) -> tuple[str, int]:
    return sha256_file(path), path.stat().st_size
