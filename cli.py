"""
CLI entry point for audio/video to text transcription.

Usage:
    python cli.py input/video.mp4
    python cli.py input/meeting.mp3 --format srt txt --model medium
    python cli.py input/ --backend faster-whisper --format srt vtt json
    python cli.py input/ --dry-run
"""

import sys
import time
import argparse
from pathlib import Path

from transcriber.backends import WHISPER_MODELS, get_backend
from transcriber.core import TranscriptionError, transcribe, get_output_paths
from transcriber.formats import SUPPORTED_FORMATS
from transcriber.utils import (
    SUPPORTED_EXTENSIONS,
    check_ffmpeg,
    detect_device,
    get_ffmpeg_version,
)


def collect_input_files(input_path: Path) -> list[Path]:
    """Collect input files from path (single file or directory)."""
    if input_path.is_file():
        return [input_path]

    if input_path.is_dir():
        files = []
        for ext in SUPPORTED_EXTENSIONS:
            files.extend(input_path.glob(f"*{ext}"))
        files.sort(key=lambda p: p.name)
        return files

    # Try glob pattern
    parent = input_path.parent
    pattern = input_path.name
    if parent.exists():
        files = sorted(parent.glob(pattern))
        return [f for f in files if f.suffix.lower() in SUPPORTED_EXTENSIONS]

    return []


def print_info(args: argparse.Namespace) -> None:
    """Print environment info before transcription."""
    device, fp16 = detect_device()
    device_str = f"GPU (CUDA, fp16)" if device == "cuda" else "CPU"

    ffmpeg_ver = get_ffmpeg_version()
    ffmpeg_str = ffmpeg_ver if ffmpeg_ver else "NOT FOUND"

    print(f"  FFmpeg:  {ffmpeg_str}")
    print(f"  Device:  {device_str}")
    print(f"  Backend: {args.backend}")
    print(f"  Model:   {args.model}")
    print(f"  Formats: {', '.join(args.format)}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="transcriber",
        description="Transcribe audio/video files to text (SRT, VTT, TXT, JSON, TSV)",
    )
    parser.add_argument(
        "input",
        help="Path to audio/video file, or directory for batch processing",
    )
    parser.add_argument(
        "--model", "-m",
        choices=WHISPER_MODELS,
        default="small",
        help="Whisper model size (default: small)",
    )
    parser.add_argument(
        "--lang", "-l",
        default=None,
        help="Force language (e.g. ru, en). If omitted - auto-detect.",
    )
    parser.add_argument(
        "--format", "-f",
        nargs="+",
        choices=SUPPORTED_FORMATS,
        default=["srt"],
        help="Output format(s) (default: srt). Can specify multiple.",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output directory (default: ./output/)",
    )
    parser.add_argument(
        "--backend", "-b",
        choices=["auto", "whisper", "faster-whisper"],
        default="auto",
        help="Transcription backend (default: auto)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without running transcription",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output",
    )

    args = parser.parse_args()

    # Resolve input
    input_path = Path(args.input).resolve()
    files = collect_input_files(input_path)

    if not files:
        print(f"Error: no supported files found at '{args.input}'", file=sys.stderr)
        print(f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}", file=sys.stderr)
        return 1

    # Output directory
    output_dir = Path(args.output) if args.output else Path("output")

    # Dry run
    if args.dry_run:
        print(f"Would transcribe {len(files)} file(s):\n")
        for f in files:
            print(f"  {f.name}")
            paths = get_output_paths(f, output_dir, args.format)
            for p in paths:
                print(f"    -> {p}")
        return 0

    # Check environment
    if not check_ffmpeg():
        print(
            "Error: FFmpeg not found in PATH.\n"
            "Install it:\n"
            "  Windows: choco install ffmpeg\n"
            "  Linux:   sudo apt install ffmpeg\n"
            "  macOS:   brew install ffmpeg",
            file=sys.stderr,
        )
        return 1

    # Verify backend is available before starting
    try:
        get_backend(args.backend)
    except ImportError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Print info
    print_info(args)

    # Process files
    total = len(files)
    errors = []

    for idx, file in enumerate(files, start=1):
        prefix = f"[{idx}/{total}] " if total > 1 else ""
        print(f"{prefix}Transcribing: {file.name}")

        start_time = time.time()
        try:
            result = transcribe(
                file_path=file,
                model=args.model,
                language=args.lang,
                backend=args.backend,
                output_dir=output_dir,
                formats=args.format,
            )

            elapsed = time.time() - start_time
            seg_count = len(result.segments)
            print(f"  Language: {result.language}")
            print(f"  Segments: {seg_count}")
            print(f"  Time: {elapsed:.1f}s")

            output_paths = get_output_paths(file, output_dir, args.format)
            for p in output_paths:
                print(f"  Saved: {p}")
            print()

        except (TranscriptionError, FileNotFoundError, RuntimeError) as e:
            print(f"  Error: {e}\n", file=sys.stderr)
            errors.append((file.name, str(e)))
            continue

    # Summary
    if total > 1:
        succeeded = total - len(errors)
        print(f"Done: {succeeded}/{total} succeeded")
        if errors:
            print("Failures:")
            for name, err in errors:
                print(f"  {name}: {err}")

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
