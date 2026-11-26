"""ASR backend protocol and result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..models import Word


class AsrError(Exception):
    pass


@dataclass
class AsrSegment:
    start_s: float
    end_s: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    words: list[Word] = field(default_factory=list)


@dataclass
class AsrResult:
    segments: list[AsrSegment]
    model_name: str
    language: str | None = None
    language_probability: float | None = None


class AsrBackend(Protocol):
    name: str

    def transcribe(
        self, samples, logical: str, language: str | None, word_timestamps: bool
    ) -> AsrResult: ...

    def detect_language(self, samples, logical: str = "base") -> tuple[str, float]: ...
