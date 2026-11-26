"""OpenAI generic cloud backstop (opt-in only). Used only for eligible languages.

Prefer ``gpt-transcribe`` (current) over the deprecated ``whisper-1``.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..config import Config
from .base import AsrError, AsrResult, AsrSegment
from .sarvam_cloud import CloudNotConfigured, CloudNotEligible


class OpenAIBackend:
    name = "openai-transcribe"

    def __init__(self, cfg: Config, api_key: str | None = None):
        self.cfg = cfg
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = cfg.cloud.fallback_model

    def eligible(self, language: str) -> bool:
        if not self.cfg.cloud.only_if_eligible_language:
            return True
        return self.cfg.is_backstop_eligible(language)

    def transcribe_file(self, path: Path, language: str | None) -> AsrResult:
        if not self.cfg.cloud.enabled:
            raise CloudNotConfigured("cloud is disabled in config")
        if language and not self.eligible(language):
            raise CloudNotEligible(f"{language} is not on the backstop-eligible list")
        if not self.api_key:
            raise CloudNotConfigured("OPENAI_API_KEY is not set")

        try:
            import httpx
        except ImportError as exc:  # noqa: BLE001
            raise CloudNotConfigured("httpx is required for the cloud backstop") from exc

        url = "https://api.openai.com/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        files = {"file": (path.name, path.read_bytes())}
        data = {"model": self.model, "response_format": "json"}
        if language:
            data["language"] = language
        try:
            with httpx.Client(timeout=300) as client:
                resp = client.post(url, headers=headers, files=files, data=data)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise AsrError(f"OpenAI request failed: {exc}") from exc

        text = (payload.get("text") or "").strip()
        segments = payload.get("segments") or []
        parsed = [
            AsrSegment(
                start_s=float(s.get("start", 0.0)),
                end_s=float(s.get("end", 0.0)),
                text=(s.get("text") or "").strip(),
            )
            for s in segments
        ]
        if not parsed and text:
            parsed = [AsrSegment(start_s=0.0, end_s=0.0, text=text)]
        return AsrResult(segments=parsed, model_name=self.model, language=language)
