"""Integration test: full pipeline with a stub ASR engine (no models required)."""

from __future__ import annotations

import json
import wave

import numpy as np
import pytest

from vtt.asr.base import AsrResult, AsrSegment
from vtt.config import load_config
from vtt.db import Database
from vtt.models import FileRecord, FileStatus, JobRecord
from vtt.pipeline import transcribe_file
from vtt.storage import ensure_dirs


class StubEngine:
    """Pretends to be the local ASR engine for the target language."""

    def __init__(self, code="en"):
        self.code = code

    def detect_language(self, samples, logical="base"):
        return self.code, 0.99

    def transcribe(self, samples, logical, language, word_timestamps, compression_ratio_threshold=None):
        dur = len(samples) / 16000.0
        return AsrResult(
            segments=[AsrSegment(0.0, max(dur, 0.1), "hello world from the stub engine")],
            model_name="stub",
            language=language or self.code,
            language_probability=0.99,
        )


def _write_wav(path, seconds=3.0, sr=16000):
    t = np.arange(int(sr * seconds)) / sr
    sig = (0.15 * np.sin(2 * np.pi * 200 * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())


@pytest.fixture()
def cfg(tmp_path):
    c = load_config()
    c.app.data_dir = tmp_path / "data"
    c.app.output_dir = tmp_path / "reports"
    c.report.formats = ["txt", "pdf"]
    ensure_dirs(c)
    return c


def test_pipeline_writes_txt_and_json(cfg, tmp_path):
    wav = tmp_path / "clip.wav"
    _write_wav(wav)

    db = Database(cfg.data_dir / "app.sqlite3")
    db.create_job(JobRecord(id="job_test", source="test", input_count=1))
    rec = FileRecord(id="file_test", job_id="job_test", original_name="clip.wav",
                     stored_path=str(wav), status=FileStatus.queued)
    db.create_file(rec)

    transcript = transcribe_file(cfg, db, rec, engine=StubEngine("en"))

    assert transcript.language.code == "en"
    assert transcript.segments and "hello world" in transcript.segments[0].text
    out_dir = cfg.output_dir / "job_test"
    txt = out_dir / "clip_transcript.txt"
    js = out_dir / "clip_transcript.json"
    assert txt.exists() and txt.stat().st_size > 0
    assert js.exists()
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["report_id"].startswith("VTT-")
    assert data["language"]["code"] == "en"
    row = db.get_file("file_test")
    assert row["status"] == FileStatus.done.value
    db.close()


def test_pipeline_reports_low_confidence_flag(cfg, tmp_path):
    wav = tmp_path / "clip.wav"
    _write_wav(wav)

    class LowConfEngine(StubEngine):
        def transcribe(self, samples, logical, language, word_timestamps, compression_ratio_threshold=None):
            dur = len(samples) / 16000.0
            return AsrResult(
                segments=[AsrSegment(0.0, max(dur, 0.1), "mumble mumble",
                                     avg_logprob=-2.5, no_speech_prob=0.1)],
                model_name="stub", language="en", language_probability=0.5,
            )

    db = Database(cfg.data_dir / "app.sqlite3")
    db.create_job(JobRecord(id="job2", source="test", input_count=1))
    rec = FileRecord(id="f2", job_id="job2", original_name="clip.wav",
                     stored_path=str(wav), status=FileStatus.queued)
    db.create_file(rec)

    transcript = transcribe_file(cfg, db, rec, engine=LowConfEngine("en"))
    assert any("low_confidence" in s.flags for s in transcript.segments)
    assert transcript.quality.low_confidence_segments >= 1
    db.close()
