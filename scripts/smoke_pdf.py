"""Smoke test for report rendering without models: writes a sample PDF + TXT.

Usage: python scripts/smoke_pdf.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vtt.config import load_config  # noqa: E402
from vtt.models import (  # noqa: E402
    FileInfo,
    LanguageInfo,
    ProcessingInfo,
    QualityInfo,
    Segment,
    Transcript,
)
from vtt.report import write_outputs  # noqa: E402
from vtt.report.pdf import PdfError  # noqa: E402
from vtt.storage import ensure_dirs  # noqa: E402


def main() -> int:
    cfg = load_config()
    ensure_dirs(cfg)
    t = Transcript(
        report_id="VTT-20261207-SMOKE1",
        file=FileInfo(name="smoke_sample.mp3", duration_s=18.4, recorded_at="2026-11-20",
                      recorded_at_source="file_mtime", processed_at="2026-12-07T10:00:00Z",
                      sha256="0" * 64),
        language=LanguageInfo(code="ta", name="Tamil", confidence=0.96),
        segments=[
            Segment(idx=1, start_s=0.0, end_s=3.4, text="வணக்கம், நலமா?"),
            Segment(idx=2, start_s=3.4, end_s=6.5, text="नमस्ते, आप कैसे हैं?", confidence=0.8,
                    flags=["low_confidence"]),
            Segment(idx=3, start_s=6.5, end_s=9.0, text="مرحبا كيف حالك"),
            Segment(idx=4, start_s=9.0, end_s=12.0, text="Hello, how are you?"),
            Segment(idx=5, start_s=12.0, end_s=15.0, text="நலம், நன்றி."),
        ],
        quality=QualityInfo(confidence=0.87, band="high", low_confidence_segments=1,
                            notes=["Tamil accuracy is best-effort; review flagged passages.",
                                   "Speaker labels unavailable (diarization disabled)."],
                            flags=["cloud_backstop_eligible"]),
        processing=ProcessingInfo(models_used=["vasista22/whisper-tamil-medium"],
                                  timestamp_mode="vad_region", rtf=0.62, processing_s=11.4),
    )
    out_dir = cfg.output_dir / "samples"
    result = write_outputs(cfg, t, out_dir, "smoke_sample", ["pdf", "txt"])
    for fmt in ("txt", "json", "pdf"):
        path = result.get(fmt)
        if isinstance(path, Path):
            print(f"{fmt}: {path} ({path.stat().st_size} bytes)")
        else:
            print(f"{fmt}: NOT WRITTEN")
    if result.get("errors"):
        print("errors:", result["errors"])
        if any("pdf" in str(e) for e in result["errors"]):
            raise PdfError("PDF rendering failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
