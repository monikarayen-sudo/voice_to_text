"""Sarvam Saaras v4 cloud backstop (opt-in only).

LOCAL IS THE MAIN ENGINE. This adapter is used only when:
  * the job explicitly enables cloud (``--allow-cloud`` / UI checkbox), AND
  * the language is on the confirmed backstop-eligible list (config), AND
  * a provider key is present.

It is the preferred backstop for Tamil and English-Tamil mixed speech.

The synchronous endpoint accepts at most 30 s of audio per request, so the caller
sends one speech unit at a time (see ``vtt.cloud``). ``timestamp_granularity=segment``
returns ``segments: [{text, start, end}]`` for saaras:v4 in codemix mode; older shapes
(``words``, the deprecated ``timestamps`` parallel lists, or a bare ``transcript``) are
parsed defensively so a provider change degrades instead of crashing.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from ..config import Config
from .base import AsrError, AsrResult, AsrSegment

# BCP-47 codes accepted by Sarvam. A language that is not here cannot be sent to this
# provider and falls through to the next backstop (OpenAI).
SARVAM_LANGUAGE_CODES: dict[str, str] = {
    "as": "as-IN", "bn": "bn-IN", "brx": "brx-IN", "doi": "doi-IN", "en": "en-IN",
    "gu": "gu-IN", "hi": "hi-IN", "kn": "kn-IN", "kok": "kok-IN", "ks": "ks-IN",
    "mai": "mai-IN", "ml": "ml-IN", "mni": "mni-IN", "mr": "mr-IN", "ne": "ne-IN",
    "od": "od-IN", "or": "od-IN", "pa": "pa-IN", "sa": "sa-IN", "sat": "sat-IN",
    "sd": "sd-IN", "ta": "ta-IN", "te": "te-IN", "ur": "ur-IN",
}
_BY_CODE = {code: lang for lang, code in SARVAM_LANGUAGE_CODES.items()}


class CloudNotConfigured(AsrError):
    pass


def _httpx_available() -> bool:
    """Whether the HTTP client is installed, without importing it just to find out."""
    from importlib.util import find_spec

    return find_spec("httpx") is not None


class CloudNotEligible(AsrError):
    pass


class SarvamBackend:
    name = "sarvam-saaras"

    def __init__(self, cfg: Config, api_key: str | None = None):
        self.cfg = cfg
        self.api_key = api_key or os.environ.get("SARVAM_API_KEY")
        self.model = cfg.cloud.model
        self.mode = cfg.cloud.mode
        self.mono_mode = cfg.cloud.mono_mode
        self.mixed_mode = cfg.cloud.mixed_mode

    # --- capability ---------------------------------------------------------

    @property
    def model_name(self) -> str:
        return f"sarvam:{self.model}"

    @property
    def price_per_minute_usd(self) -> float:
        return self.cfg.cloud.price_per_minute_usd

    def eligible(self, language: str) -> bool:
        if not self.cfg.cloud.only_if_eligible_language:
            return True
        return self.cfg.is_backstop_eligible(language)

    def supports(self, language: str) -> bool:
        return _language_code(language) is not None

    def mode_for(self, language: str | None) -> str:
        """`transcribe` keeps a pure Tamil/Hindi call in its own script.

        `codemix` is only right when the call really alternates languages; on a pure
        Tamil call it writes English loanwords in Latin, which costs accuracy against a
        Tamil-script reference (24.5% vs 9.1% CER on the same clip).
        """
        return self.mixed_mode if language and "+" in language else self.mono_mode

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
            raise CloudNotConfigured("SARVAM_API_KEY is not set")
        code = _language_code(language)
        if code is None:
            raise CloudNotEligible(f"{language or 'unknown'} is not supported by Sarvam")

        if not _httpx_available():
            raise CloudNotConfigured("httpx is required for the cloud backstop")

        fields: dict[str, str] = {
            "model": self.model,
            "mode": self.mode_for(language),
            "language_code": code,
            "timestamp_granularity": self.cfg.cloud.timestamp_granularity,
        }
        keyterms = [t for t in self.cfg.cloud.keyterms if t][:50]
        if keyterms:
            fields["keyterms"] = json.dumps(keyterms)

        url = "https://api.sarvam.ai/speech-to-text"
        headers = {"api-subscription-key": self.api_key}
        files = {"file": (filename, data, "audio/wav")}
        payload = _post_json(
            url, headers, files, fields, self.cfg.cloud.timeout_s, self.cfg.cloud.retries
        )
        return _parse_response(payload, language)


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
    raise AsrError(f"Sarvam request failed: {last}{detail}")


def _parse_response(payload: dict, language: str | None) -> AsrResult:
    transcript = (payload.get("transcript") or payload.get("text") or "").strip()
    parsed: list[AsrSegment] = []

    for seg in payload.get("segments") or []:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        parsed.append(
            AsrSegment(
                start_s=float(seg.get("start", 0.0) or 0.0),
                end_s=float(seg.get("end", 0.0) or 0.0),
                text=text,
            )
        )

    if not parsed:
        words = payload.get("words") or []
        if words:
            parsed = _group_words(words)

    if not parsed:
        stamps = payload.get("timestamps") or {}
        chunks = stamps.get("words") or []
        starts = stamps.get("start_time_seconds") or []
        ends = stamps.get("end_time_seconds") or []
        if chunks and len(starts) == len(chunks) and len(ends) == len(chunks):
            parsed = [
                AsrSegment(start_s=float(s), end_s=float(e), text=str(t).strip())
                for t, s, e in zip(chunks, starts, ends, strict=False)
                if str(t).strip()
            ]

    if not parsed and transcript:
        # A bare transcript has no timing. Adopt it as one span; the caller clamps the end
        # to the unit duration, so the line still carries a real start time.
        parsed = [AsrSegment(start_s=0.0, end_s=0.0, text=transcript)]

    detected = _language_from_code(payload.get("language_code")) or language
    return AsrResult(
        segments=parsed,
        model_name=f"sarvam:{payload.get('model') or 'saaras'}",
        language=detected,
        language_probability=_as_float(payload.get("language_probability")),
    )


def _group_words(words: list[dict], max_seconds: float = 12.0) -> list[AsrSegment]:
    """Group word timings into readable lines (the word list alone would be one line each)."""
    out: list[AsrSegment] = []
    current: list[str] = []
    start = end = 0.0
    for w in words:
        text = (w.get("text") or w.get("word") or "").strip()
        if not text:
            continue
        w_start = float(w.get("start", 0.0) or 0.0)
        w_end = float(w.get("end", w_start) or w_start)
        if current and (w_end - start > max_seconds or text.endswith((".", "?", "!", "।"))):
            out.append(AsrSegment(start_s=start, end_s=end, text=" ".join(current)))
            current = []
        if not current:
            start = w_start
        current.append(text)
        end = w_end
    if current:
        out.append(AsrSegment(start_s=start, end_s=end, text=" ".join(current)))
    return out


def _language_code(language: str | None) -> str | None:
    """BCP-47 code for the language we want the provider to expect.

    For a code-mixed call ("en+ta") the Indic member is the one that decides the script,
    so it is sent rather than the English part.
    """
    if not language:
        return "unknown"
    parts = [p for p in language.split("+") if p]
    for part in parts:
        if part != "en" and part in SARVAM_LANGUAGE_CODES:
            return SARVAM_LANGUAGE_CODES[part]
    for part in parts:
        if part in SARVAM_LANGUAGE_CODES:
            return SARVAM_LANGUAGE_CODES[part]
    return None


def _language_from_code(code: str | None) -> str | None:
    if not code:
        return None
    return _BY_CODE.get(code)


def _as_float(value) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
