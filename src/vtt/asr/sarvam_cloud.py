"""Sarvam Saaras v4 cloud backstop (opt-in only).

LOCAL IS THE MAIN ENGINE. This adapter is used only when:
  * the job explicitly enables cloud (``--allow-cloud`` / UI checkbox), AND
  * the language is on the confirmed backstop-eligible list (config).

It is the preferred backstop for Tamil and English-Tamil mixed speech.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..config import Config
from ..models import Word
from .base import AsrError, AsrResult, AsrSegment


class CloudNotConfigured(AsrError):
    pass


class CloudNotEligible(AsrError):
    pass


class SarvamBackend:
    name = "sarvam-saaras"

    def __init__(self, cfg: Config, api_key: str | None = None):
        self.cfg = cfg
        self.api_key = api_key or os.environ.get("SARVAM_API_KEY")
        self.model = cfg.cloud.model
        self.mode = cfg.cloud.mode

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
            raise CloudNotConfigured("SARVAM_API_KEY is not set")

        try:
            import httpx
        except ImportError as exc:  # noqa: BLE001
            raise CloudNotConfigured("httpx is required for the cloud backstop") from exc

        url = "https://api.sarvam.ai/speech-to-text"
        headers = {"api-subscription-key": self.api_key}
        files = {"file": (path.name, path.read_bytes())}
        data = {"model": self.model, "mode": self.mode}
        try:
            with httpx.Client(timeout=300) as client:
                resp = client.post(url, headers=headers, files=files, data=data)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise AsrError(f"Sarvam request failed: {exc}") from exc

        text = payload.get("transcript") or payload.get("text") or ""
        segments = payload.get("segments") or []
        parsed = [
            AsrSegment(
                start_s=float(s.get("start", 0.0)),
                end_s=float(s.get("end", 0.0)),
                text=(s.get("text") or "").strip(),
                words=[
                    Word(w=(w.get("word") or "").strip(),
                         start_s=float(w.get("start", 0.0)),
                         end_s=float(w.get("end", 0.0)))
                    for w in s.get("words", [])
                ],
            )
            for s in segments
        ]
        if not parsed and text:
            parsed = [AsrSegment(start_s=0.0, end_s=0.0, text=text.strip())]
        return AsrResult(segments=parsed, model_name=f"sarvam:{self.model}", language=language)
