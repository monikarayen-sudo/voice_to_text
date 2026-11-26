"""English-Hindi (Hinglish) helper.

Uses the Hinglish fine-tune when configured and available, otherwise falls back to
the base Whisper model. Mixed output is always flagged best-effort.
"""

from __future__ import annotations

from ..config import Config
from ..logging import get_logger
from .base import AsrResult
from .faster_whisper import AsrEngine

log = get_logger("asr.hinglish")


class HinglishBackend:
    name = "faster-whisper-hinglish"

    def __init__(self, cfg: Config, engine: AsrEngine):
        self.cfg = cfg
        self.engine = engine
        self.logical = "en_hi" if "en_hi" in cfg.asr.models else "base"

    def transcribe(self, samples, language: str | None = None, word_timestamps: bool = True) -> AsrResult:
        return self.engine.transcribe(
            samples, logical=self.logical, language=language, word_timestamps=word_timestamps
        )
