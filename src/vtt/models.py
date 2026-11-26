"""Domain models shared across the pipeline (canonical transcript representation)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class FileStatus(str, Enum):
    queued = "queued"
    decoding = "decoding"
    transcribing = "transcribing"
    diarizing = "diarizing"
    reporting = "reporting"
    done = "done"
    failed = "failed"
    cancelled = "cancelled"


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    completed_with_errors = "completed_with_errors"
    cancelled = "cancelled"
    failed = "failed"


class Word(BaseModel):
    w: str
    start_s: float
    end_s: float
    p: float | None = None


class Segment(BaseModel):
    idx: int
    start_s: float
    end_s: float
    text: str
    speaker: str | None = None
    confidence: float | None = None
    flags: list[str] = Field(default_factory=list)
    words: list[Word] = Field(default_factory=list)
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None


class LanguageInfo(BaseModel):
    code: str
    name: str
    confidence: float
    mixed: bool = False
    detected: list[str] = Field(default_factory=list)
    manual: bool = False


class QualityInfo(BaseModel):
    confidence: float | None = None
    band: str = "unknown"
    low_confidence_segments: int = 0
    speech_ratio: float | None = None
    flags: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class FileInfo(BaseModel):
    name: str
    sha256: str | None = None
    size_bytes: int | None = None
    duration_s: float | None = None
    container: str | None = None
    audio_codec: str | None = None
    recorded_at: str | None = None
    recorded_at_source: str | None = None
    processed_at: str | None = None


class ProcessingInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    pipeline_version: str = "0.1.0"
    backend: str = "faster-whisper"
    models_used: list[str] = Field(default_factory=list)
    timestamp_mode: str = "word"
    compute_type: str = "int8"
    device: str = "cpu"
    unit_seconds: float = 28.0
    overlap_seconds: float = 0.5
    diarization: str | None = None
    processing_s: float | None = None
    rtf: float | None = None
    cost_usd: float | None = None
    cost_basis: str = "local compute only"
    cloud_backstop_used: bool = False


class Speaker(BaseModel):
    label: str
    speech_s: float | None = None


class Transcript(BaseModel):
    """Canonical intermediate representation (schema v1)."""

    schema_version: str = "1.0"
    report_id: str
    file: FileInfo
    language: LanguageInfo
    speakers: list[Speaker] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    quality: QualityInfo = Field(default_factory=QualityInfo)
    processing: ProcessingInfo = Field(default_factory=ProcessingInfo)

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)


class FileRecord(BaseModel):
    id: str
    job_id: str
    original_name: str
    stored_path: str
    sha256: str | None = None
    size_bytes: int | None = None
    duration_s: float | None = None
    container: str | None = None
    audio_codec: str | None = None
    status: FileStatus = FileStatus.queued
    progress: float = 0.0
    language: str | None = None
    language_confidence: float | None = None
    mixed_language: bool = False
    model: str | None = None
    compute_type: str | None = None
    processing_s: float | None = None
    rtf: float | None = None
    cost_usd: float | None = None
    error_type: str | None = None
    error_message: str | None = None


class JobRecord(BaseModel):
    id: str
    source: str = "cli"
    input_count: int = 0
    succeeded: int = 0
    failed: int = 0
    cancelled: int = 0
    status: JobStatus = JobStatus.queued
