"""Root Gradio launcher: `python app.py` (also available as `vtt ui`)."""

from __future__ import annotations

from vtt.config import load_config
from vtt.ui import build_ui

if __name__ == "__main__":
    cfg = load_config()
    build_ui(cfg).launch(server_name=cfg.app.bind, server_port=7860)
