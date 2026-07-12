"""Transcription backends: OpenAI Whisper and faster-whisper."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from transcriber.utils import detect_device


@dataclass
class Segment:
    """A transcription segment with timing and text."""
    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    """Result of a transcription."""
    segments: list[Segment]
    language: str
    duration: float | None = None


WHISPER_MODELS = ("tiny", "base", "small", "medium", "large")


class TranscriptionBackend(ABC):
    """Abstract base for transcription backends."""

    @abstractmethod
    def transcribe(
        self,
        file_path: Path,
        model_name: str = "small",
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe an audio/video file."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend's dependencies are installed."""
        ...


class WhisperBackend(TranscriptionBackend):
    """OpenAI Whisper backend (pip install openai-whisper)."""

    def __init__(self):
        self._model = None
        self._model_name = None

    def is_available(self) -> bool:
        try:
            import whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def transcribe(
        self,
        file_path: Path,
        model_name: str = "small",
        language: str | None = None,
    ) -> TranscriptionResult:
        import whisper

        device, fp16 = detect_device()

        # Reuse loaded model if same name
        if self._model is None or self._model_name != model_name:
            self._model = whisper.load_model(model_name, device=device)
            self._model_name = model_name

        result = self._model.transcribe(
            str(file_path),
            language=language,
            fp16=fp16,
            verbose=False,
        )

        segments = [
            Segment(start=seg["start"], end=seg["end"], text=seg["text"].strip())
            for seg in result["segments"]
        ]

        return TranscriptionResult(
            segments=segments,
            language=result.get("language", "unknown"),
        )


class FasterWhisperBackend(TranscriptionBackend):
    """faster-whisper backend (pip install faster-whisper). ~4x faster on CPU."""

    def __init__(self):
        self._model = None
        self._model_name = None

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def transcribe(
        self,
        file_path: Path,
        model_name: str = "small",
        language: str | None = None,
    ) -> TranscriptionResult:
        from faster_whisper import WhisperModel

        device, _ = detect_device()
        compute_type = "float16" if device == "cuda" else "int8"

        # Reuse loaded model if same name
        if self._model is None or self._model_name != model_name:
            self._model = WhisperModel(model_name, device=device, compute_type=compute_type)
            self._model_name = model_name

        raw_segments, info = self._model.transcribe(
            str(file_path),
            language=language,
            vad_filter=True,
        )

        segments = [
            Segment(start=seg.start, end=seg.end, text=seg.text.strip())
            for seg in raw_segments
        ]

        return TranscriptionResult(
            segments=segments,
            language=info.language,
            duration=info.duration,
        )


def get_backend(name: str = "auto") -> TranscriptionBackend:
    """Get a transcription backend by name.

    Args:
        name: "whisper", "faster-whisper", or "auto" (tries faster-whisper first).
    """
    if name == "faster-whisper":
        backend = FasterWhisperBackend()
        if not backend.is_available():
            raise ImportError(
                "faster-whisper is not installed. Install with: pip install faster-whisper"
            )
        return backend

    if name == "whisper":
        backend = WhisperBackend()
        if not backend.is_available():
            raise ImportError(
                "openai-whisper is not installed. Install with: pip install openai-whisper"
            )
        return backend

    # Auto: prefer faster-whisper, fallback to whisper
    faster = FasterWhisperBackend()
    if faster.is_available():
        return faster

    openai = WhisperBackend()
    if openai.is_available():
        return openai

    raise ImportError(
        "No transcription backend available. Install one of:\n"
        "  pip install openai-whisper\n"
        "  pip install faster-whisper"
    )
