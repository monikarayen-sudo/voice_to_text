"""Storage: paths, safe filenames, atomic writes, retention/deletion."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
from pathlib import Path

from .config import Config

_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def ensure_dirs(cfg: Config) -> None:
    for sub in ("uploads", "work", "reports", "logs", "jobs", "archive", "models"):
        (cfg.data_dir / sub).mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def safe_stem(name: str) -> str:
    """Sanitise a file stem for use in a report filename (keeps Unicode letters)."""
    stem = Path(name).stem
    stem = _UNSAFE.sub("_", stem).strip(" .")
    if not stem:
        stem = "recording"
    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"_{stem}"
    return stem[:120]


def unique_path(path: Path) -> Path:
    """Return a non-existing path by appending _1, _2, ... before the suffix."""
    if not path.exists():
        return path
    for i in range(1, 10_000):
        candidate = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"could not find a free name for {path}")


def atomic_write_text(path: Path, text: str, bom: bool = False) -> None:
    """Write UTF-8 text atomically.

    `bom=True` prefixes a UTF-8 BOM so the TXT report opens with correct Tamil/Hindi
    text in Windows tools that assume the system codepage (older Notepad, Excel).
    """
    data = text.encode("utf-8")
    if bom and not data.startswith(b"\xef\xbb\xbf"):
        data = b"\xef\xbb\xbf" + data
    _atomic_write_bytes(path, data)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    _atomic_write_bytes(path, data)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_id(prefix: str) -> str:
    import uuid

    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def new_report_id() -> str:
    import random

    stamp = time.strftime("%Y%m%d", time.gmtime())
    suffix = "".join(random.choice("0123456789ABCDEF") for _ in range(6))
    return f"VTT-{stamp}-{suffix}"


def delete_file_record(cfg: Config, paths: list[Path]) -> None:
    """Best-effort overwrite then delete. SSD wear-levelling makes this imperfect."""
    for path in paths:
        try:
            if path.is_file():
                size = path.stat().st_size
                with path.open("r+b") as fh:
                    fh.write(b"\x00" * min(size, 1 << 20))
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass
