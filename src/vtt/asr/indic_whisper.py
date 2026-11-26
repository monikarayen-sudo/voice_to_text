"""Indic fine-tune backend (Tamil / Hindi).

These Whisper fine-tunes were trained with timestamp prediction disabled, so we
never request timestamp tokens; segment times come from the VAD regions instead.
This backend is a thin wrapper that forces ``word_timestamps=False``.
"""

from __future__ import annotations

from ..config import Config
from .base import AsrResult
from .faster_whisper import AsrEngine


class IndicBackend:
    name = "faster-whisper-indic"

    def __init__(self, cfg: Config, engine: AsrEngine):
        self.cfg = cfg
        self.engine = engine

    def transcribe(self, samples, logical: str, language: str | None, word_timestamps: bool = False) -> AsrResult:
        return self.engine.transcribe(samples, logical=logical, language=language, word_timestamps=False)
