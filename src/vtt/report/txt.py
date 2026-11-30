"""Plain UTF-8 TXT report renderer."""

from __future__ import annotations

from ..models import Transcript


def render_txt(t: Transcript) -> str:
    lines: list[str] = []
    lines.append(f"Report ID: {t.report_id}")
    lines.append(f"File: {t.file.name}")
    if t.file.duration_s is not None:
        lines.append(f"Duration: {_hms(t.file.duration_s)}")
    if t.file.recorded_at:
        lines.append(f"Date: {t.file.recorded_at} ({t.file.recorded_at_source})")
    if t.file.processed_at:
        lines.append(f"Processed: {t.file.processed_at}")
    lang = t.language
    lines.append(
        f"Language: {lang.name} ({lang.code}) | Confidence: {lang.confidence:.0%} | "
        f"Mixed: {'Yes' if lang.mixed else 'No'}"
    )
    speakers = ", ".join(s.label for s in t.speakers) if t.speakers else "not available"
    conf = f"{t.quality.confidence:.0%} ({t.quality.band})" if t.quality.confidence is not None else "n/a"
    lines.append(f"Speakers: {speakers} | Overall confidence: {conf} | "
                 f"Low-confidence segments: {t.quality.low_confidence_segments}")
    lines.append(f"Engine: {t.processing.backend} ({', '.join(t.processing.models_used) or 'n/a'})")
    if t.file.sha256:
        lines.append(f"Input SHA-256: {t.file.sha256}")
    lines.append("")

    lines.append("TRANSCRIPT")
    if not t.segments:
        lines.append("(no speech detected)")
    for seg in t.segments:
        prefix = "[LOW CONFIDENCE] " if "low_confidence" in seg.flags else ""
        speaker = f"{seg.speaker}: " if seg.speaker else ""
        lines.append(f"{prefix}[{_hmsms(seg.start_s)} - {_hmsms(seg.end_s)}] {speaker}{seg.text}")
    lines.append("")

    if t.quality.notes or t.quality.flags:
        lines.append("QUALITY NOTES")
        for note in t.quality.notes:
            lines.append(f"- {note}")
        if t.quality.flags:
            lines.append(f"Flags: {', '.join(t.quality.flags)}")
        lines.append("")

    lines.append("PROCESSING DETAILS")
    lines.append(f"Pipeline: {t.processing.pipeline_version}")
    lines.append(f"Model: {', '.join(t.processing.models_used) or 'n/a'} | "
                 f"Compute: {t.processing.compute_type} | Device: {t.processing.device}")
    lines.append(f"Timestamp mode: {t.processing.timestamp_mode} | "
                 f"Unit: {t.processing.unit_seconds:g}s | Overlap: {t.processing.overlap_seconds:g}s")
    if t.processing.rtf is not None:
        lines.append(f"RTF: {t.processing.rtf:.3f} | Processing time: {_hms(t.processing.processing_s or 0)}")
    if t.processing.cloud_backstop_used:
        lines.append("Cloud backstop: used (opt-in)")
    lines.append(f"Cost: {t.processing.cost_basis}"
                 + (f" (USD {t.processing.cost_usd:.4f})" if t.processing.cost_usd else ""))
    return "\n".join(lines) + "\n"


def _hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _hmsms(seconds: float) -> str:
    # Round once, in milliseconds. Rounding the seconds and the fraction separately
    # adds a whole second whenever the fraction is >= .5 (1.808 rendered as 00:00:02.808),
    # which also made adjacent transcript lines appear out of order.
    total_ms = int(round(seconds * 1000))
    s, ms = divmod(total_ms, 1000)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
