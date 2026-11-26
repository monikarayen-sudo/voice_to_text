"""PDF rendering: Jinja2 HTML -> Playwright Chromium print-to-PDF.

Playwright gives correct shaping for Tamil, Devanagari, Arabic (RTL) and CJK, and
produces selectable text. It is an optional dependency (``pip install .[pdf]``).
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..models import Transcript

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_ENV = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
)


class PdfError(Exception):
    pass


def render_html(t: Transcript) -> str:
    template = _ENV.get_template("report.html.j2")
    return template.render(
        t=t,
        duration=_hms(t.file.duration_s or 0),
        proc_time=_hms(t.processing.processing_s or 0),
        lid_conf=f"{t.language.confidence:.0%}",
        overall_conf=(f"{t.quality.confidence:.0%} ({t.quality.band})" if t.quality.confidence is not None else "n/a"),
        speakers=", ".join(s.label for s in t.speakers) if t.speakers else "not available",
        rtl={"ar", "ur", "fa", "he"},
        fmt=_hms,
    )


def render_pdf(transcript: Transcript, out_path: Path) -> Path:
    html = render_html(transcript)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:  # noqa: BLE001
        raise PdfError("Playwright is not installed; run: pip install .[pdf] && playwright install chromium") from exc

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = "<div style='font-size:8px;color:#888;width:100%;padding:0 16mm;'>Transcript Report</div>"
    footer = (
        "<div style='font-size:8px;color:#888;width:100%;padding:0 16mm;"
        "display:flex;justify-content:space-between;'>"
        f"<span>{transcript.report_id} &middot; Confidential</span>"
        "<span>Page <span class='pageNumber'></span> of <span class='totalPages'></span></span></div>"
    )
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.set_content(html, wait_until="load")
            page.pdf(
                path=str(out_path),
                format="A4",
                print_background=True,
                display_header_footer=True,
                header_template=header,
                footer_template=footer,
                margin={"top": "18mm", "bottom": "20mm", "left": "16mm", "right": "16mm"},
            )
            browser.close()
    except Exception as exc:  # noqa: BLE001
        raise PdfError(f"PDF rendering failed: {exc}") from exc
    return out_path


def _hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"
