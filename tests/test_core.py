"""Tests for transcriber.core module."""

from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from transcriber.backends import Segment, TranscriptionResult
from transcriber.core import transcribe, get_output_paths, TranscriptionError


@pytest.fixture
def mock_result():
    return TranscriptionResult(
        segments=[
            Segment(start=0.0, end=2.0, text="Hello"),
            Segment(start=2.0, end=4.0, text="World"),
        ],
        language="en",
        duration=4.0,
    )


class TestTranscribe:
    @patch("transcriber.core.check_ffmpeg", return_value=True)
    @patch("transcriber.core.get_backend")
    def test_basic_transcription(self, mock_get_backend, mock_ffmpeg, tmp_path, mock_result):
        # Create a fake input file
        input_file = tmp_path / "test.mp4"
        input_file.touch()

        mock_backend = MagicMock()
        mock_backend.transcribe.return_value = mock_result
        mock_get_backend.return_value = mock_backend

        output_dir = tmp_path / "out"
        result = transcribe(
            file_path=input_file,
            model="tiny",
            output_dir=output_dir,
            formats=["srt"],
        )

        assert result.language == "en"
        assert len(result.segments) == 2
        assert (output_dir / "test.srt").exists()

    @patch("transcriber.core.check_ffmpeg", return_value=True)
    @patch("transcriber.core.get_backend")
    def test_multiple_formats(self, mock_get_backend, mock_ffmpeg, tmp_path, mock_result):
        input_file = tmp_path / "test.mp3"
        input_file.touch()

        mock_backend = MagicMock()
        mock_backend.transcribe.return_value = mock_result
        mock_get_backend.return_value = mock_backend

        output_dir = tmp_path / "out"
        transcribe(
            file_path=input_file,
            output_dir=output_dir,
            formats=["srt", "vtt", "txt", "json", "tsv"],
        )

        assert (output_dir / "test.srt").exists()
        assert (output_dir / "test.vtt").exists()
        assert (output_dir / "test.txt").exists()
        assert (output_dir / "test.json").exists()
        assert (output_dir / "test.tsv").exists()

    def test_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            transcribe(file_path=tmp_path / "nonexistent.mp4")

    @patch("transcriber.core.check_ffmpeg", return_value=True)
    def test_unsupported_format(self, mock_ffmpeg, tmp_path):
        input_file = tmp_path / "test.pdf"
        input_file.touch()

        with pytest.raises(TranscriptionError, match="Unsupported file format"):
            transcribe(file_path=input_file)

    @patch("transcriber.core.check_ffmpeg", return_value=False)
    def test_no_ffmpeg(self, mock_ffmpeg, tmp_path):
        input_file = tmp_path / "test.mp4"
        input_file.touch()

        with pytest.raises(RuntimeError, match="FFmpeg not found"):
            transcribe(file_path=input_file)

    @patch("transcriber.core.check_ffmpeg", return_value=True)
    @patch("transcriber.core.get_backend")
    def test_backend_error_wrapped(self, mock_get_backend, mock_ffmpeg, tmp_path):
        input_file = tmp_path / "test.mp4"
        input_file.touch()

        mock_backend = MagicMock()
        mock_backend.transcribe.side_effect = RuntimeError("OOM")
        mock_get_backend.return_value = mock_backend

        with pytest.raises(TranscriptionError, match="Transcription failed"):
            transcribe(file_path=input_file, output_dir=tmp_path / "out")

    @patch("transcriber.core.check_ffmpeg", return_value=True)
    @patch("transcriber.core.get_backend")
    def test_memory_error(self, mock_get_backend, mock_ffmpeg, tmp_path):
        input_file = tmp_path / "test.mp4"
        input_file.touch()

        mock_backend = MagicMock()
        mock_backend.transcribe.side_effect = MemoryError()
        mock_get_backend.return_value = mock_backend

        with pytest.raises(TranscriptionError, match="Not enough memory"):
            transcribe(file_path=input_file, output_dir=tmp_path / "out")

    @patch("transcriber.core.check_ffmpeg", return_value=True)
    @patch("transcriber.core.get_backend")
    def test_output_to_input_parent(self, mock_get_backend, mock_ffmpeg, tmp_path, mock_result):
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        input_file = subdir / "test.mp4"
        input_file.touch()

        mock_backend = MagicMock()
        mock_backend.transcribe.return_value = mock_result
        mock_get_backend.return_value = mock_backend

        result = transcribe(file_path=input_file, output_dir=None, formats=["srt"])

        assert result.language == "en"
        assert (subdir / "test.srt").exists()


class TestGetOutputPaths:
    def test_single_format(self, tmp_path):
        paths = get_output_paths(tmp_path / "video.mp4", tmp_path / "out", ["srt"])
        assert paths == [tmp_path / "out" / "video.srt"]

    def test_multiple_formats(self, tmp_path):
        paths = get_output_paths(tmp_path / "audio.wav", tmp_path / "out", ["srt", "vtt", "txt"])
        assert paths == [
            tmp_path / "out" / "audio.srt",
            tmp_path / "out" / "audio.vtt",
            tmp_path / "out" / "audio.txt",
        ]

    def test_default_output_dir(self, tmp_path):
        input_file = tmp_path / "subdir" / "test.mp3"
        paths = get_output_paths(input_file, None, ["json"])
        assert paths == [tmp_path / "subdir" / "test.json"]
