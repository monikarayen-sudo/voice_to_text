from vtt.models import (
    FileInfo,
    LanguageInfo,
    ProcessingInfo,
    QualityInfo,
    Segment,
    Transcript,
)
from vtt.report.txt import render_txt


def _sample():
    return Transcript(
        report_id="VTT-20261207-ABC123",
        file=FileInfo(name="sample.mp3", duration_s=12.5, recorded_at="2026-11-20",
                      recorded_at_source="file_mtime", processed_at="2026-12-07T10:00:00Z",
                      sha256="deadbeef"),
        language=LanguageInfo(code="ta", name="Tamil", confidence=0.96),
        segments=[
            Segment(idx=1, start_s=0.0, end_s=3.4, text="வணக்கம்"),
            Segment(idx=2, start_s=3.4, end_s=7.0, text="நலம்", flags=["low_confidence"]),
        ],
        quality=QualityInfo(confidence=0.85, band="high", low_confidence_segments=1,
                            notes=["example note"], flags=["mixed_language"]),
        processing=ProcessingInfo(models_used=["vasista22/whisper-tamil-medium"],
                                  timestamp_mode="vad_region", rtf=0.62, processing_s=7.8),
    )


def test_txt_contains_key_fields():
    text = render_txt(_sample())
    assert "Report ID: VTT-20261207-ABC123" in text
    assert "Tamil (ta)" in text
    assert "வணக்கம்" in text
    assert "[LOW CONFIDENCE]" in text
    assert "QUALITY NOTES" in text
    assert "PROCESSING DETAILS" in text


def test_txt_opens_in_windows_tools(tmp_path):
    """A BOM keeps Tamil/Hindi readable in tools that assume the system codepage."""
    from vtt.storage import atomic_write_text

    path = tmp_path / "r_transcript.txt"
    atomic_write_text(path, render_txt(_sample()), bom=True)
    data = path.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    assert "வணக்கம்" in data.decode("utf-8-sig")
