"""Gradio web UI (localhost). Upload a batch, watch progress, download reports."""

from __future__ import annotations

from pathlib import Path

from .batch import run_batch
from .config import Config
from .logging import get_logger

log = get_logger("ui")


def build_ui(cfg: Config):
    import gradio as gr

    def run(files, language, allow_cloud):
        if not files:
            return "No files selected.", []
        paths = [Path(f.name if hasattr(f, "name") else f) for f in files]
        try:
            result = run_batch(
                cfg, paths,
                allow_cloud=bool(allow_cloud),
                language=language if language and language != "auto" else None,
            )
        except SystemExit as exc:
            return f"Error: {exc}", []
        out_dir = cfg.output_dir / result.job_id
        reports = sorted(out_dir.glob("*.pdf")) + sorted(out_dir.glob("*.txt"))
        status = (
            f"job {result.job_id}: {result.succeeded} succeeded, {result.failed} failed "
            f"of {result.total}."
        )
        return status, [str(p) for p in reports]

    with gr.Blocks(title="Voice-to-Text Agent") as demo:
        gr.Markdown(
            "# Voice-to-Text Agent\n"
            "Local-first transcription to one PDF + TXT per recording. "
            "Cloud is an opt-in backstop for eligible languages only."
        )
        with gr.Row():
            files = gr.Files(label="Audio / video files", file_types=[
                ".mp3", ".wav", ".m4a", ".mp4", ".ogg", ".flac"
            ])
        with gr.Row():
            language = gr.Dropdown(
                choices=["auto", "en", "ta", "hi", "es", "fr", "de", "pt", "it", "ar", "zh"],
                value="auto", label="Language (auto = detect)",
            )
            allow_cloud = gr.Checkbox(
                label="Allow cloud backstop (eligible languages only; sends audio to a provider)",
                value=False,
            )
        run_btn = gr.Button("Transcribe", variant="primary")
        status = gr.Textbox(label="Status", interactive=False)
        outputs = gr.Files(label="Reports")
        run_btn.click(run, inputs=[files, language, allow_cloud], outputs=[status, outputs])
    return demo
