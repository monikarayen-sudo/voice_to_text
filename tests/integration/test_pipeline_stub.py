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


def test_pipeline_adopts_cloud_backstop_when_opted_in(cfg, tmp_path, monkeypatch):
    from vtt.cloud import CloudOutcome
    from vtt.models import Segment

    cfg.cloud.enabled = True
    wav = tmp_path / "clip.wav"
    _write_wav(wav)

    seen: dict = {}

    def fake_backstop(cfg_, waveform, units, language, duration_s):
        seen.update(language=language, units=len(units), duration=duration_s)
        return CloudOutcome(
            used=True,
            segments=[Segment(idx=1, start_s=0.0, end_s=3.0, text="cloud text",
                              flags=["cloud_transcript", "cloud_unscored"])],
            model="sarvam:saaras:v4",
            provider="sarvam-saaras",
            cost_usd=0.0003,
            minutes=0.05,
            price_per_minute_usd=0.006,
            units_sent=len(units),
            note="Cloud backstop supplied the transcript.",
        )

    monkeypatch.setattr("vtt.pipeline.try_cloud_backstop", fake_backstop)

    db = Database(cfg.data_dir / "app.sqlite3")
    db.create_job(JobRecord(id="job3", source="test", input_count=1))
    rec = FileRecord(id="f3", job_id="job3", original_name="clip.wav",
                     stored_path=str(wav), status=FileStatus.queued)
    db.create_file(rec)

    transcript = transcribe_file(
        cfg, db, rec, engine=StubEngine("ta"), allow_cloud=True, language_override="ta"
    )
    assert seen["language"] == "ta"
    assert seen["units"] >= 1
    assert transcript.segments[0].text == "cloud text"
    assert transcript.processing.cloud_backstop_used is True
    assert transcript.processing.cost_usd == 0.0003
    assert "sarvam:saaras:v4" in transcript.processing.cost_basis
    assert transcript.processing.models_used == ["sarvam:saaras:v4"]
    assert transcript.quality.confidence is None
    assert any("Cloud backstop supplied" in n for n in transcript.quality.notes)
    db.close()


def test_pipeline_keeps_local_when_cloud_has_no_key(cfg, tmp_path, monkeypatch):
    cfg.cloud.enabled = True
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    wav = tmp_path / "clip.wav"
    _write_wav(wav)

    db = Database(cfg.data_dir / "app.sqlite3")
    db.create_job(JobRecord(id="job5", source="test", input_count=1))
    rec = FileRecord(id="f5", job_id="job5", original_name="clip.wav",
                     stored_path=str(wav), status=FileStatus.queued)
    db.create_file(rec)

    transcript = transcribe_file(
        cfg, db, rec, engine=StubEngine("ta"), allow_cloud=True, language_override="ta"
    )
    assert transcript.processing.cloud_backstop_used is False
    assert transcript.segments[0].text.startswith("hello world")
    assert any("not used" in n for n in transcript.quality.notes)
    db.close()


def test_pipeline_notes_when_cloud_flag_is_set_but_config_is_off(cfg, tmp_path, monkeypatch):
    cfg.cloud.enabled = False
    wav = tmp_path / "clip.wav"
    _write_wav(wav)

    monkeypatch.setattr(
        "vtt.pipeline.try_cloud_backstop",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call provider")),
    )

    db = Database(cfg.data_dir / "app.sqlite3")
    db.create_job(JobRecord(id="job6", source="test", input_count=1))
    rec = FileRecord(id="f6", job_id="job6", original_name="clip.wav",
                     stored_path=str(wav), status=FileStatus.queued)
    db.create_file(rec)

    transcript = transcribe_file(
        cfg, db, rec, engine=StubEngine("en"), allow_cloud=True
    )
    assert transcript.processing.cloud_backstop_used is False
    assert any("disabled in config" in n for n in transcript.quality.notes)
    db.close()


def test_pipeline_ignores_cloud_when_not_opted_in(cfg, tmp_path, monkeypatch):
    cfg.cloud.enabled = True
    wav = tmp_path / "clip.wav"
    _write_wav(wav)

    def boom(*args, **kwargs):
        raise AssertionError("cloud backstop must not run without --allow-cloud")

    monkeypatch.setattr("vtt.pipeline.try_cloud_backstop", boom)

    db = Database(cfg.data_dir / "app.sqlite3")
    db.create_job(JobRecord(id="job4", source="test", input_count=1))
    rec = FileRecord(id="f4", job_id="job4", original_name="clip.wav",
                     stored_path=str(wav), status=FileStatus.queued)
    db.create_file(rec)

    transcript = transcribe_file(cfg, db, rec, engine=StubEngine("en"))
    assert transcript.processing.cloud_backstop_used is False
    assert transcript.segments[0].text.startswith("hello world")
    db.close()

