"""Eval manifest loading (JSONL)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalItem:
    id: str
    path: Path
    language: str
    reference: Path | None = None
    languages: list[str] = field(default_factory=list)
    condition: str = "clear"
    speakers: int = 1
    duration_s: float | None = None
    license: str = "unknown"
    entities: list[str] = field(default_factory=list)


def load_manifest(path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    base = path.parent
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        raw = json.loads(line)
        items.append(
            EvalItem(
                id=raw["id"],
                path=_rel(base, raw["path"]),
                language=raw["language"],
                reference=_rel(base, raw["reference"]) if raw.get("reference") else None,
                languages=raw.get("languages", []),
                condition=raw.get("condition", "clear"),
                speakers=raw.get("speakers", 1),
                duration_s=raw.get("duration_s"),
                license=raw.get("license", "unknown"),
                entities=raw.get("entities", []),
            )
        )
    return items


def _rel(base: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p).resolve()
