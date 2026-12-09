"""Load secrets from the project-root ``.env`` file.

The file is gitignored and parse-compatible with python-dotenv. Real environment
variables always win, so a shell export or CI secret overrides the file.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LOADED = False


def load_env(path: Path | None = None) -> None:
    """Load ``.env`` once; silently do nothing when it or dotenv is absent."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - package is a declared dependency
        return
    load_dotenv(env_path, override=False)
