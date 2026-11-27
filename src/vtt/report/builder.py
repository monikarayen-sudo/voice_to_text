"""Report builder: assemble the canonical transcript and write outputs atomically."""

from __future__ import annotations

import traceback
from pathlib import Path

from ..config import Config
from ..logging import get_logger
from ..models import (
    FileInfo,
    LanguageInfo,
    ProcessingInfo,
    QualityInfo,
    Segment,
    Speaker,
    Transcript,
)
from ..storage import atomic_write_text
from .pdf import PdfError, render_pdf
from .txt import render_txt

log = get_logger("report")


def build_transcript(
    *,
    report_id: str,
    file: FileInfo,
    language: LanguageInfo,
    segments: list[Segment],
    quality: QualityInfo,
    processing: ProcessingInfo,
    speakers: list[Speaker] | None = None,
) -> Transcript:
    return Transcript(
        report_id=report_id,
        file=file,
        language=language,
        speakers=speakers or [],
        segments=segments,
        quality=quality,
        processing=processing,
    )


def write_outputs(
    cfg: Config,
    transcript: Transcript,
    out_dir: Path,
    stem: str,
    formats: list[str] | None = None,
) -> dict[str, object]:
    """Write TXT / JSON / PDF. Returns {paths..., 'errors': [...]}.

    TXT is always written; PDF failure is recorded (not fatal) so a partial report
    still exists, but the caller can see and surface the error.
    """
    formats = formats or cfg.report.formats
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {"errors": []}

    txt_path = out_dir / f"{stem}_transcript.txt"
    atomic_write_text(txt_path, render_txt(transcript), bom=True)
    result["txt"] = txt_path

    # Canonical JSON is always written (internal + optional download) so reports can
    # be re-rendered without re-running ASR.
    json_path = out_dir / f"{stem}_transcript.json"
    atomic_write_text(json_path, transcript.to_json())
    result["json"] = json_path

    if "pdf" in formats:
        pdf_path = out_dir / f"{stem}_transcript.pdf"
        try:
            render_pdf(transcript, pdf_path)
            result["pdf"] = pdf_path
        except PdfError as exc:
            log.warning("PDF rendering failed for %s: %s", stem, exc)
            (result["errors"]).append(f"pdf: {exc}")  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            log.warning("PDF rendering error for %s: %s\n%s", stem, exc, traceback.format_exc())
            (result["errors"]).append(f"pdf: {exc}")  # type: ignore[union-attr]

    return result
