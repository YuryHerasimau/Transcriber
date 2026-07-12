"""Core transcription orchestrator."""

from __future__ import annotations

from pathlib import Path

from transcriber.backends import (
    Segment,
    TranscriptionBackend,
    TranscriptionResult,
    get_backend,
)
from transcriber.formats import FORMAT_EXTENSIONS, write_output
from transcriber.utils import check_ffmpeg, is_supported_file

# Re-export for package-level imports
__all__ = ["transcribe", "TranscriptionResult", "Segment"]


class TranscriptionError(Exception):
    """Raised when transcription fails."""


def transcribe(
    file_path: str | Path,
    *,
    model: str = "small",
    language: str | None = None,
    backend: str = "auto",
    output_dir: str | Path | None = None,
    formats: list[str] | None = None,
) -> TranscriptionResult:
    """Transcribe an audio/video file and save in specified formats.

    Args:
        file_path: Path to input audio/video file.
        model: Whisper model size (tiny, base, small, medium, large).
        language: Language code (e.g. "ru", "en"). None for auto-detect.
        backend: Backend to use ("whisper", "faster-whisper", "auto").
        output_dir: Directory for output files. None = same dir as input.
        formats: Output formats (srt, vtt, txt, json, tsv). Default: ["srt"].

    Returns:
        TranscriptionResult with segments and detected language.

    Raises:
        TranscriptionError: If transcription fails.
        FileNotFoundError: If input file doesn't exist.
        RuntimeError: If FFmpeg is not available.
    """
    input_path = Path(file_path).resolve()

    # Validate input
    if not input_path.exists():
        raise FileNotFoundError(f"File not found: {input_path}")

    if not is_supported_file(input_path):
        raise TranscriptionError(
            f"Unsupported file format: {input_path.suffix}. "
            f"Supported: mp4, mp3, wav, m4a, ogg, flac, webm, mkv, avi, mov"
        )

    # Check FFmpeg
    if not check_ffmpeg():
        raise RuntimeError(
            "FFmpeg not found. Install it:\n"
            "  Windows: choco install ffmpeg\n"
            "  Linux:   sudo apt install ffmpeg\n"
            "  macOS:   brew install ffmpeg"
        )

    # Set defaults
    if formats is None:
        formats = ["srt"]

    # Get backend
    transcription_backend: TranscriptionBackend = get_backend(backend)

    # Transcribe
    try:
        result = transcription_backend.transcribe(
            file_path=input_path,
            model_name=model,
            language=language,
        )
    except MemoryError:
        raise TranscriptionError(
            f"Not enough memory to transcribe '{input_path.name}'. "
            "Try a smaller model (--model tiny) or a shorter file."
        )
    except Exception as e:
        raise TranscriptionError(f"Transcription failed: {e}") from e

    # Write outputs
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = input_path.parent

    output_base = out_dir / input_path.stem

    for fmt in formats:
        write_output(result.segments, output_base, fmt, result=result)

    return result


def get_output_paths(input_path: str | Path, output_dir: str | Path | None, formats: list[str]) -> list[Path]:
    """Preview output file paths without running transcription."""
    inp = Path(input_path).resolve()
    if output_dir is not None:
        out_dir = Path(output_dir)
    else:
        out_dir = inp.parent

    return [out_dir / f"{inp.stem}{FORMAT_EXTENSIONS[fmt]}" for fmt in formats]
