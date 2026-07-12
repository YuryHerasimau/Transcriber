"""Utility functions: timestamps, environment checks, GPU detection."""

import shutil
import subprocess


SUPPORTED_EXTENSIONS = {
    ".mp4", ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".mkv", ".avi", ".mov",
}


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds to SRT timestamp: HH:MM:SS,mmm"""
    total_ms = max(0, round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def format_timestamp_vtt(seconds: float) -> str:
    """Format seconds to VTT timestamp: HH:MM:SS.mmm"""
    total_ms = max(0, round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02}:{m:02}:{s:02}.{ms:03}"


def check_ffmpeg() -> bool:
    """Check if FFmpeg is available in PATH."""
    return shutil.which("ffmpeg") is not None


def get_ffmpeg_version() -> str | None:
    """Get FFmpeg version string, or None if not available."""
    if not check_ffmpeg():
        return None
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        first_line = result.stdout.split("\n")[0]
        return first_line
    except (subprocess.TimeoutExpired, OSError):
        return None


def detect_device() -> tuple[str, bool]:
    """Detect best available device. Returns (device, use_fp16)."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", True
    except ImportError:
        pass
    return "cpu", False


def is_supported_file(path) -> bool:
    """Check if file has a supported audio/video extension."""
    from pathlib import Path
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS
