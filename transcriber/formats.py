"""Output format writers: SRT, VTT, TXT, JSON, TSV."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from transcriber.utils import format_timestamp_srt, format_timestamp_vtt

if TYPE_CHECKING:
    from transcriber.backends import Segment, TranscriptionResult


def write_srt(segments: list[Segment], output_path: Path) -> None:
    """Write segments as SubRip (.srt) subtitles."""
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            f.write(f"{i}\n")
            f.write(
                f"{format_timestamp_srt(seg.start)} --> "
                f"{format_timestamp_srt(seg.end)}\n"
            )
            f.write(f"{seg.text}\n\n")


def write_vtt(segments: list[Segment], output_path: Path) -> None:
    """Write segments as WebVTT (.vtt) subtitles."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for i, seg in enumerate(segments, start=1):
            f.write(f"{i}\n")
            f.write(
                f"{format_timestamp_vtt(seg.start)} --> "
                f"{format_timestamp_vtt(seg.end)}\n"
            )
            f.write(f"{seg.text}\n\n")


def write_txt(segments: list[Segment], output_path: Path) -> None:
    """Write segments as plain text (no timestamps)."""
    with open(output_path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(f"{seg.text}\n")


def write_json(segments: list[Segment], output_path: Path, result: TranscriptionResult | None = None) -> None:
    """Write segments as JSON with metadata."""
    data = {
        "language": result.language if result else "unknown",
        "segments": [
            {
                "index": i,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
            }
            for i, seg in enumerate(segments, start=1)
        ],
    }
    if result and result.duration is not None:
        data["duration"] = result.duration

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_tsv(segments: list[Segment], output_path: Path) -> None:
    """Write segments as TSV (start, end, text)."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("start\tend\ttext\n")
        for seg in segments:
            f.write(f"{seg.start:.3f}\t{seg.end:.3f}\t{seg.text}\n")


# Registry of format writers
FORMAT_WRITERS = {
    "srt": write_srt,
    "vtt": write_vtt,
    "txt": write_txt,
    "json": write_json,
    "tsv": write_tsv,
}

FORMAT_EXTENSIONS = {
    "srt": ".srt",
    "vtt": ".vtt",
    "txt": ".txt",
    "json": ".json",
    "tsv": ".tsv",
}

SUPPORTED_FORMATS = list(FORMAT_WRITERS.keys())


def write_output(
    segments: list[Segment],
    output_path: Path,
    fmt: str,
    result: TranscriptionResult | None = None,
) -> None:
    """Write segments in the specified format.

    Args:
        segments: List of transcription segments.
        output_path: Path to output file (extension will be set automatically).
        fmt: Output format name (srt, vtt, txt, json, tsv).
        result: Full transcription result (used for metadata in JSON).
    """
    if fmt not in FORMAT_WRITERS:
        raise ValueError(f"Unsupported format: {fmt}. Supported: {SUPPORTED_FORMATS}")

    ext = FORMAT_EXTENSIONS[fmt]
    final_path = output_path.with_suffix(ext)

    writer = FORMAT_WRITERS[fmt]
    if fmt == "json":
        writer(segments, final_path, result)
    else:
        writer(segments, final_path)
