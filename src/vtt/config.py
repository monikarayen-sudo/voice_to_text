"""Configuration: typed settings loaded from YAML + environment.

The local engine is the main engine for every language. The cloud is an opt-in
backstop only (see PLAN.md sections 2.5 and 11).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data_dir: Path = Path("./data")
    output_dir: Path = Path("./reports")
    retention_days: int = 30
    delete_audio_after_report: bool = True
    bind: str = "127.0.0.1"
    ui_password_env: str = "VTT_UI_PASSWORD"
    max_file_hours: float = 4.0


class VADConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    min_silence_ms: int = 500
    min_speech_ms: int = 250
    speech_pad_ms: int = 400
    # Silero speech probability threshold. 0.5 is the upstream default and works on
    # wideband audio, but on narrowband (8 kHz) telephone calls — which is exactly what
    # a call-centre product receives — half the speech falls below it and whole turns
    # are discarded. 0.2 recovers the same regions as wideband; 0.15 starts merging
    # turns across silence.
    threshold: float = 0.2


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    max_seconds: float = 28.0
    # Tamil/Hindi fine-tunes truncate long-form audio: on a 24 s unit the Hindi model wrote
    # one turn and silently dropped the other ~15 s. Capping Indic units at 10 s recovered
    # ~50% more text on calls, at the cost of more decode calls.
    indic_max_seconds: float = 10.0
    overlap_seconds: float = 0.5
    vad: VADConfig = Field(default_factory=VADConfig)


class AsrConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    backend: str = "faster-whisper"
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = 16
    beam_size: int = 5
    temperature: list[float] = Field(default_factory=lambda: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    condition_on_previous_text: bool = False
    no_speech_threshold: float = 0.6
    compression_ratio_threshold: float = 2.4
    # Decoder fallback bar for non-Latin scripts. Higher than the confidence flag bar
    # (confidence.nonlatin_compression_ratio) because each retry re-decodes the window.
    nonlatin_compression_ratio: float = 4.0
    models: dict[str, str] = Field(default_factory=dict)
    timestamp_mode: dict[str, str] = Field(default_factory=dict)
    # Logical model used for language identification and as the first pass on
    # code-mixed audio. "en" is large-v3-turbo: multilingual, and ~3x cheaper than
    # large-v3, so LID no longer costs a full large-v3 encode per window.
    # Logical model used for language identification and for ambiguous code-mixed units.
    # `tiny` is ~100x cheaper than turbo (LID cost was ~1.1x realtime with large models)
    # and scored 20/20 on the call-centre set.
    lid_model: str = "tiny"
    # Stronger model used only to tell Tamil from Hindi on pooled Indic audio (one call
    # per mixed file). Turbo, not large-v3, keeps that call cheap.
    lid_strong_model: str = "en"
    # Collapse spoken digit runs (Tamil/Hindi number words) into numerals so an agent can
    # paste an order ID or phone number. Prose numbers are left alone.
    normalize_spoken_digits: bool = True
    # How mixed en+ta / en+hi audio is decoded:
    #   per_unit_route - fast multilingual pass per VAD unit, Indic units re-decoded
    #                    with the Tamil/Hindi fine-tune (default)
    #   turbo_per_unit - as above but never re-decode (fastest; weaker Indic)
    #   base_per_chunk - base Whisper with per-unit auto language detection
    #   indic_model    - force the Tamil/Hindi fine-tune (all text in that script)
    mixed_strategy: str = "per_unit_route"


class LanguagesConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    priority: list[str] = Field(default_factory=lambda: ["en", "ta", "hi"])
    extended: list[str] = Field(default_factory=lambda: ["es", "fr", "de", "pt", "it", "ar", "zh"])
    mixed: list[str] = Field(default_factory=lambda: ["en+ta", "en+hi"])
    cloud_backstop_eligible: list[str] = Field(
        default_factory=lambda: [
            "ta", "en+ta", "hi", "en+hi",
            "en", "zh", "hi", "es", "fr", "ar", "bn", "pt", "ru", "ur",
        ]
    )


class LidConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    strategy: str = "whisper-aggregate"
    fallback: str = "glotlid"
    min_confidence: float = 0.60
    # Below this per-window confidence the cheap LID model is re-checked with the strong
    # one (tiny called a short Tamil clip Italian at 0.61).
    escalate_below: float = 0.75
    mixed_threshold: float = 0.20


class DiarizationConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    backend: str = "pyannote-community-1"
    hf_token_env: str = "HF_TOKEN"


class ConfidenceConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    low_word_prob: float = 0.35
    low_avg_logprob: float = -1.0
    high_no_speech_prob: float = 0.60
    high_compression_ratio: float = 2.4
    # Non-Latin scripts (Tamil, Devanagari, Arabic, CJK, ...) compress differently, so a
    # higher bar is used to avoid false "possible_hallucination" flags.
    nonlatin_compression_ratio: float = 3.0
    low_segment_word_ratio: float = 0.20


class ReportConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    formats: list[str] = Field(default_factory=lambda: ["pdf", "txt"])
    org_name: str = "Voice-to-Text Agent"
    logo: str | None = None
    include_json: bool = False


class CloudConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    role: str = "backstop"
    only_if_eligible_language: bool = True
    provider: str = "sarvam"
    model: str = "saaras:v4"
    # A pure Indic call should come back in that script; only an actually mixed call
    # wants Latin words left in English. Measured on one Tamil call: codemix CER 24.5%,
    # transcribe CER 9.1%, same audio and model.
    mode: str = "codemix"
    mono_mode: str = "transcribe"
    mixed_mode: str = "codemix"
    # Sarvam Speech-to-Text (REST) is Rs 0.49 per audio minute on pay-as-you-go,
    # billed per second (docs, Dec 2026). At ~Rs 88/USD that is $0.0056/min.
    price_per_minute_usd: float = 0.0056
    fallback_provider: str = "openai"
    fallback_model: str = "gpt-transcribe"
    fallback_price_per_minute_usd: float = 0.006
    # saaras:v4 returns {text, start, end} per chunk; without this the response has no
    # timing at all and every line would collapse to the unit start.
    timestamp_granularity: str = "segment"
    # Optional domain bias (brand names, product names). Sarvam accepts up to 50 terms.
    keyterms: list[str] = Field(default_factory=list)
    timeout_s: float = 120.0
    retries: int = 2


class CostConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    local_gpu_hourly_usd: float = 0.0
    local_cpu_hourly_usd: float = 0.0
    electricity_usd_per_kwh: float = 0.15


class Config(BaseModel):
    model_config = ConfigDict(extra="ignore")

    app: AppConfig = Field(default_factory=AppConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    languages: LanguagesConfig = Field(default_factory=LanguagesConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    lid: LidConfig = Field(default_factory=LidConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    confidence: ConfidenceConfig = Field(default_factory=ConfidenceConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    cloud: CloudConfig = Field(default_factory=CloudConfig)
    cost: CostConfig = Field(default_factory=CostConfig)

    # ---- derived paths ----
    @property
    def data_dir(self) -> Path:
        return _resolve(self.app.data_dir)

    @property
    def output_dir(self) -> Path:
        return _resolve(self.app.output_dir)

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    def model_id(self, logical: str) -> str:
        """Map a logical model name (en, ta, hi, base, en_hi) to an id or local path."""
        return self.asr.models.get(logical, logical)

    def resolve_model(self, logical: str) -> str:
        """Return a local converted-model path when present, else the model id.

        The convention is that converted models live under data/models/<slug>, where
        the slug is the model id with '/' and ':' replaced by '__'.
        """
        model_id = self.model_id(logical)
        candidate = self.models_dir / _slug(model_id)
        if candidate.exists() and any(candidate.iterdir()):
            return str(candidate)
        return model_id

    def timestamp_mode(self, logical: str) -> str:
        return self.asr.timestamp_mode.get(logical, "word")

    def is_backstop_eligible(self, code: str) -> bool:
        return code in self.languages.cloud_backstop_eligible


def _slug(value: str) -> str:
    return value.replace("/", "__").replace(":", "-").replace("\\", "__")


def _resolve(path: Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    app = raw.setdefault("app", {})
    if os.environ.get("VTT_DATA_DIR"):
        app["data_dir"] = os.environ["VTT_DATA_DIR"]
    if os.environ.get("VTT_OUTPUT_DIR"):
        app["output_dir"] = os.environ["VTT_OUTPUT_DIR"]
    return raw


def load_config(path: str | Path | None = None) -> Config:
    """Load YAML config, then overlay environment overrides."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    raw = _apply_env_overrides(raw)
    return Config.model_validate(raw)
