"""`vtt doctor`: environment diagnostics for the demo machine."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .logging import get_logger
from .storage import ensure_dirs

log = get_logger("doctor")

OK, WARN, FAIL = "ok", "warn", "fail"


@dataclass
class Check:
    name: str
    status: str
    detail: str


def collect(cfg: Config) -> list[Check]:
    checks: list[Check] = []

    # Python
    py = sys.version.split()[0]
    checks.append(Check("Python", OK if sys.version_info >= (3, 12) else WARN, f"{py} ({platform.system()})"))

    # CPU / RAM
    try:
        import psutil

        cores = psutil.cpu_count(logical=True)
        ram = psutil.virtual_memory().total / (1024 ** 3)
        checks.append(Check("CPU/RAM", OK, f"{cores} logical cores, {ram:.1f} GB RAM"))
    except ImportError:
        checks.append(Check("CPU/RAM", WARN, "psutil not installed"))

    # core libraries
    checks.append(_module("av (PyAV)", "av"))
    checks.append(_module("faster-whisper", "faster_whisper"))
    checks.append(_module("ctranslate2", "ctranslate2"))
    checks.append(_module("jinja2", "jinja2"))
    checks.append(_module("typer", "typer"))
    checks.append(_module("rapidfuzz", "rapidfuzz"))

    # optional: PDF + UI
    checks.append(_optional("playwright", "playwright", "pip install .[pdf] then playwright install chromium"))
    checks.append(_optional("gradio (UI)", "gradio", "pip install .[ui]"))

    # ffmpeg is NOT required (PyAV bundles FFmpeg libraries)
    ffmpeg = shutil.which("ffmpeg")
    checks.append(Check("ffmpeg on PATH", OK, ffmpeg or "not needed (PyAV bundles FFmpeg)"))

    # fonts for Indic/Arabic/CJK shaping
    checks.append(_fonts())

    # writable data/output dirs + disk
    try:
        ensure_dirs(cfg)
        (cfg.data_dir / ".write_test").write_text("ok", encoding="utf-8")
        (cfg.data_dir / ".write_test").unlink()
        checks.append(Check("data/output dirs", OK, f"writable ({cfg.data_dir})"))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("data/output dirs", FAIL, str(exc)))

    try:
        import psutil

        usage = psutil.disk_usage(str(cfg.data_dir.anchor or Path.cwd().anchor or "C:\\"))
        free = usage.free / (1024 ** 3)
        checks.append(Check("disk free", OK if free > 5 else WARN, f"{free:.1f} GB free on {cfg.data_dir.anchor}"))
    except Exception:  # noqa: BLE001
        checks.append(Check("disk free", WARN, "unavailable"))

    # model availability
    from .models_setup import cached_models

    for logical, model_id, available in cached_models(cfg):
        checks.append(
            Check(f"model:{logical}", OK if available else WARN,
                  f"{model_id}" + ("" if available else " (not downloaded/converted yet)"))
        )

    checks.append(Check("HF_TOKEN", OK, "set" if os.environ.get("HF_TOKEN") else "not set (only needed for gated models)"))
    checks.append(_cloud(cfg))
    return checks


def _cloud(cfg: Config) -> Check:
    """Cloud is opt-in: report whether it is armed, not whether it is off."""
    if not cfg.cloud.enabled:
        return Check("cloud backstop", OK, "disabled by default (opt-in per job)")
    key = "SARVAM_API_KEY" if cfg.cloud.provider == "sarvam" else "OPENAI_API_KEY"
    if os.environ.get(key):
        return Check("cloud backstop", OK, f"{cfg.cloud.provider} enabled, {key} set")
    return Check("cloud backstop", WARN, f"{cfg.cloud.provider} enabled but {key} is not set")


def _module(name: str, import_name: str) -> Check:
    try:
        mod = __import__(import_name)
        version = getattr(mod, "__version__", "")
        return Check(name, OK, f"installed {version}".strip())
    except Exception as exc:  # noqa: BLE001
        return Check(name, FAIL, f"missing ({exc})")


def _optional(name: str, import_name: str, hint: str) -> Check:
    try:
        __import__(import_name)
        return Check(name, OK, "installed")
    except Exception:  # noqa: BLE001
        return Check(name, WARN, f"optional, not installed ({hint})")


def _fonts() -> Check:
    candidates = {
        "Noto Sans Tamil": "NotoSansTamil",
        "Noto Sans Devanagari": "NotoSansDevanagari",
        "Noto Sans Arabic": "NotoSansArabic",
        "Noto Sans CJK": "NotoSansCJK",
        "Nirmala UI": "Nirmala",
    }
    font_dirs = [Path("C:/Windows/Fonts"), Path.home() / "AppData/Local/Microsoft/Windows/Fonts"]
    found: list[str] = []
    for label, needle in candidates.items():
        for directory in font_dirs:
            if directory.exists() and any(needle.lower() in f.name.lower() for f in directory.glob("*")):
                found.append(label)
                break
    if "Nirmala UI" in found:
        return Check("Indic/Arabic fonts", OK, f"found: {', '.join(found)}")
    if found:
        return Check("Indic/Arabic fonts", OK, f"found: {', '.join(found)}")
    return Check("Indic/Arabic fonts", WARN, "no Tamil/Devanagari/Arabic fonts detected; install Noto fonts")


def render(checks: list[Check]) -> str:
    icons = {OK: "[ok]  ", WARN: "[warn]", FAIL: "[FAIL]"}
    width = max(len(c.name) for c in checks) + 2
    lines = [f"{icons[c.status]} {c.name.ljust(width)} {c.detail}" for c in checks]
    fails = sum(1 for c in checks if c.status == FAIL)
    warns = sum(1 for c in checks if c.status == WARN)
    lines.append("")
    lines.append(f"{len(checks)} checks: {fails} failed, {warns} warnings")
    return "\n".join(lines)
