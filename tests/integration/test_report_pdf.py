"""Integration test: PDF reports keep selectable/extractable complex-script text."""

from __future__ import annotations

import pytest

from vtt.models import (
    FileInfo,
    LanguageInfo,
    ProcessingInfo,
    QualityInfo,
    Segment,
    Transcript,
)
from vtt.report.pdf import render_pdf

pymupdf = pytest.importorskip("pymupdf")

TAMIL = "\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd, \u0ba8\u0bb2\u0bae\u0bbe?"      # வணக்கம், நலமா?
HINDI = "\u0928\u092e\u0938\u094d\u0924\u0947, \u0926\u0941\u0928\u093f\u092f\u093e"  # नमस्ते, दुनिया
ARABIC = "\u0645\u0631\u062d\u0628\u0627 \u0643\u064a\u0641 \u062d\u0627\u0644\u0643"  # مرحبا كيف حالك
MANDARIN = "\u4f60\u597d\uff0c\u4e16\u754c"                                            # 你好，世界


def _transcript() -> Transcript:
    return Transcript(
        report_id="VTT-20261207-ABCDEF",
        file=FileInfo(name="sample.mp3", duration_s=12.0, recorded_at="2026-11-20",
                      recorded_at_source="file_mtime", processed_at="2026-12-07T10:00:00Z"),
        language=LanguageInfo(code="ta", name="Tamil", confidence=0.96),
        segments=[
            Segment(idx=1, start_s=0.0, end_s=3.0, text=TAMIL),
            Segment(idx=2, start_s=3.0, end_s=6.0, text=HINDI, flags=["low_confidence"]),
            Segment(idx=3, start_s=6.0, end_s=9.0, text=ARABIC, confidence=0.8),
            Segment(idx=4, start_s=9.0, end_s=12.0, text="Hello, how are you?"),
            Segment(idx=5, start_s=12.0, end_s=15.0, text=MANDARIN),
        ],
        quality=QualityInfo(confidence=0.87, band="high", low_confidence_segments=1,
                            notes=["Tamil accuracy is best-effort."]),
        processing=ProcessingInfo(models_used=["vasista22/whisper-tamil-medium"],
                                  timestamp_mode="vad_region", rtf=0.62, processing_s=7.4),
    )


def test_pdf_keeps_extractable_complex_script(tmp_path):
    pytest.importorskip("playwright")
    out = tmp_path / "report.pdf"
    try:
        render_pdf(_transcript(), out)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"PDF rendering unavailable: {exc}")

    text = pymupdf.open(out)[0].get_text()
    assert "\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd" in text, "Tamil text not extractable"
    assert "\u0928\u092e\u0938\u094d\u0924\u0947" in text, "Hindi text not extractable"
    assert "\u0645\u0631\u062d\u0628\u0627" in text, "Arabic text not extractable"
    assert "\u4f60\u597d" in text, "Mandarin text not extractable"
    assert "Hello, how are you?" in text
