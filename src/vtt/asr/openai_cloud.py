"""OpenAI generic cloud backstop (opt-in only). Used only for eligible languages.

Prefer ``gpt-transcribe`` (current) over the deprecated ``whisper-1``. This is the
fallback provider: it covers the non-Indic languages Sarvam cannot take (es, fr, de,
pt, it, ar, zh). The response is a single transcript without timing, so the caller
spans it over the unit it belongs to.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from ..config import Config
from .base import AsrError, AsrResult, AsrSegment
from .sarvam_cloud import CloudNotConfigured, CloudNotEligible, _httpx_available


class OpenAIBackend:
    name = "openai-transcribe"

    def __init__(self, cfg: Config, api_key: str | None = None):
        self.cfg = cfg
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = cfg.cloud.fallback_model

    # --- capability ---------------------------------------------------------

    @property
    def model_name(self) -> str:
        return f"openai:{self.model}"

    @property
    def price_per_minute_usd(self) -> float:
        return self.cfg.cloud.fallback_price_per_minute_usd

    def eligible(self, language: str) -> bool:
        if not self.cfg.cloud.only_if_eligible_language:
            return True
        return self.cfg.is_backstop_eligible(language)

    def supports(self, language: str) -> bool:
        return True

    def configured(self) -> bool:
        return bool(self.api_key)

    # --- transport ----------------------------------------------------------

    def transcribe_file(self, path: Path, language: str | None) -> AsrResult:
        return self.transcribe_bytes(path.read_bytes(), path.name, language)

    def transcribe_bytes(self, data: bytes, filename: str, language: str | None) -> AsrResult:
        if not self.cfg.cloud.enabled:
            raise CloudNotConfigured("cloud is disabled in config")
        if language and not self.eligible(language):
            raise CloudNotEligible(f"{language} is not on the backstop-eligible list")
        if not self.api_key:
            raise CloudNotConfigured("OPENAI_API_KEY is not set")

        if not _httpx_available():
            raise CloudNotConfigured("httpx is required for the cloud backstop")

        url = "https://api.openai.com/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        files = {"file": (filename, data, "audio/wav")}
        fields: dict[str, str] = {"model": self.model, "response_format": "json"}
        code = _bare_language(language)
        if code:
            fields["language"] = code

        payload = _post_json(
            url, headers, files, fields, self.cfg.cloud.timeout_s, self.cfg.cloud.retries
        )
        text = (payload.get("text") or "").strip()
        if not text:
            raise AsrError("OpenAI returned an empty transcript")
        return AsrResult(
            segments=[AsrSegment(start_s=0.0, end_s=0.0, text=text)],
            model_name=self.model_name,
            language=language,
        )


def _bare_language(language: str | None) -> str | None:
    """ISO-639-1 for the language that decides the script (en+ta -> ta)."""
    if not language:
        return None
    parts = [p for p in language.split("+") if p]
    for part in parts:
        if part != "en":
            return part
    return parts[0] if parts else None


def _post_json(url, headers, files, fields, timeout_s, retries) -> dict:
    import httpx

    last: Exception | None = None
    for attempt in range(max(0, retries) + 1):
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(url, headers=headers, files=files, data=fields)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                    retry_after = float(resp.headers.get("retry-after", 0) or 0)
                    time.sleep(min(8.0, max(retry_after, 1.5 * (2**attempt))))
                    last = AsrError(f"HTTP {resp.status_code}")
                    continue
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < retries:
                time.sleep(1.5 * (2**attempt))
                continue
            break
    detail = ""
    if isinstance(last, Exception) and hasattr(last, "response"):
        response = last.response
        detail = f" ({response.status_code}: {response.text[:300]})"
    raise AsrError(f"OpenAI request failed: {last}{detail}")
