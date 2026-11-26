"""Local ASR engine backed by faster-whisper (CTranslate2).

Holds a lazy cache of models keyed by resolved model id. The local engine is the
MAIN engine for every language; the cloud is only an opt-in backstop.
"""

from __future__ import annotations

from ..config import Config
from ..logging import get_logger
from ..models import Word
from .base import AsrError, AsrResult, AsrSegment

log = get_logger("asr")


class _ModelCache:
    def __init__(self) -> None:
        self._models: dict[str, object] = {}

    def get(self, model_id: str, cfg: Config):
        if model_id not in self._models:
            from faster_whisper import WhisperModel

            log.info("loading model %s (device=%s, compute=%s)", model_id, cfg.asr.device, cfg.asr.compute_type)
            self._models[model_id] = WhisperModel(
                model_id,
                device=cfg.asr.device,
                compute_type=cfg.asr.compute_type,
                cpu_threads=cfg.asr.cpu_threads,
                num_workers=1,
            )
        return self._models[model_id]

    def loaded(self) -> list[str]:
        return list(self._models)


class AsrEngine:
    """faster-whisper backend with a shared model cache."""

    name = "faster-whisper"

    def __init__(self, cfg: Config, cache: _ModelCache | None = None):
        self.cfg = cfg
        self.cache = cache or _ModelCache()

    def _resolve(self, logical: str) -> str:
        return self.cfg.resolve_model(logical)

    def transcribe(
        self,
        samples,
        logical: str,
        language: str | None,
        word_timestamps: bool,
        compression_ratio_threshold: float | None = None,
    ) -> AsrResult:
        model_id = self._resolve(logical)
        if logical == "ta_fallback" or logical not in self.cfg.asr.models:
            logical = "base" if logical not in self.cfg.asr.models else logical
            model_id = self._resolve(logical)
        try:
            model = self.cache.get(model_id, self.cfg)
        except Exception as exc:  # noqa: BLE001
            raise AsrError(f"could not load model {model_id}: {exc}") from exc

        crt = (
            compression_ratio_threshold
            if compression_ratio_threshold is not None
            else self.cfg.asr.compression_ratio_threshold
        )
        try:
            segments_iter, info = model.transcribe(
                samples,
                language=language,
                beam_size=self.cfg.asr.beam_size,
                temperature=self.cfg.asr.temperature,
                condition_on_previous_text=self.cfg.asr.condition_on_previous_text,
                word_timestamps=word_timestamps,
                no_speech_threshold=self.cfg.asr.no_speech_threshold,
                compression_ratio_threshold=crt,
                vad_filter=False,
            )
            segments = [_to_segment(s, word_timestamps) for s in segments_iter]
        except Exception as exc:  # noqa: BLE001
            raise AsrError(f"transcription failed for {model_id}: {exc}") from exc

        return AsrResult(
            segments=segments,
            model_name=model_id,
            language=getattr(info, "language", language),
            language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
        )

    def detect_language(self, samples, logical: str = "base") -> tuple[str, float]:
        try:
            language, probability, _all = self.detect_language_full(samples, logical)
            return language, float(probability)
        except Exception as exc:  # noqa: BLE001
            log.warning("language detection failed (%s); defaulting to en", exc)
            return "en", 0.0

    def detect_language_full(self, samples, logical: str = "base"):
        """Return (language, probability, all_language_probs) from Whisper."""
        model_id = self._resolve(logical)
        model = self.cache.get(model_id, self.cfg)
        return model.detect_language(samples)


def _to_segment(seg, word_timestamps: bool) -> AsrSegment:
    words: list[Word] = []
    if word_timestamps and getattr(seg, "words", None):
        for w in seg.words:
            words.append(
                Word(
                    w=(w.word or "").strip(),
                    start_s=float(w.start or 0.0),
                    end_s=float(w.end or 0.0),
                    p=float(getattr(w, "probability", 0.0) or 0.0),
                )
            )
    return AsrSegment(
        start_s=float(seg.start),
        end_s=float(seg.end),
        text=(seg.text or "").strip(),
        avg_logprob=float(getattr(seg, "avg_logprob", 0.0) or 0.0),
        no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
        compression_ratio=float(getattr(seg, "compression_ratio", 0.0) or 0.0),
        words=words,
    )
