"""Tests for transcriber.utils module."""

import pytest
from unittest.mock import patch

from transcriber.utils import (
    format_timestamp_srt,
    format_timestamp_vtt,
    check_ffmpeg,
    is_supported_file,
    detect_device,
    SUPPORTED_EXTENSIONS,
)


class TestFormatTimestampSrt:
    def test_zero(self):
        assert format_timestamp_srt(0.0) == "00:00:00,000"

    def test_simple_seconds(self):
        assert format_timestamp_srt(5.0) == "00:00:05,000"

    def test_milliseconds(self):
        assert format_timestamp_srt(1.234) == "00:00:01,234"

    def test_minutes(self):
        assert format_timestamp_srt(65.5) == "00:01:05,500"

    def test_hours(self):
        assert format_timestamp_srt(3661.123) == "01:01:01,123"

    def test_large_value(self):
        assert format_timestamp_srt(7200.0) == "02:00:00,000"

    def test_negative_clamped_to_zero(self):
        assert format_timestamp_srt(-1.0) == "00:00:00,000"

    def test_rounding(self):
        # 1.9999 rounds to 2000ms = 2 seconds exactly
        result = format_timestamp_srt(1.9999)
        assert result == "00:00:02,000"

    def test_rounding_no_overflow(self):
        # 1.9994 rounds to 1999ms
        result = format_timestamp_srt(1.9994)
        assert result == "00:00:01,999"

    def test_typical_whisper_values(self):
        assert format_timestamp_srt(12.48) == "00:00:12,480"
        assert format_timestamp_srt(156.72) == "00:02:36,720"


class TestFormatTimestampVtt:
    def test_zero(self):
        assert format_timestamp_vtt(0.0) == "00:00:00.000"

    def test_uses_dot_not_comma(self):
        result = format_timestamp_vtt(1.234)
        assert "." in result
        assert "," not in result
        assert result == "00:00:01.234"

    def test_minutes_and_hours(self):
        assert format_timestamp_vtt(3661.5) == "01:01:01.500"


class TestCheckFfmpeg:
    @patch("shutil.which", return_value="/usr/bin/ffmpeg")
    def test_available(self, mock_which):
        assert check_ffmpeg() is True

    @patch("shutil.which", return_value=None)
    def test_not_available(self, mock_which):
        assert check_ffmpeg() is False


class TestDetectDevice:
    @patch("torch.cuda.is_available", return_value=True)
    def test_cuda_available(self, mock_cuda):
        device, fp16 = detect_device()
        assert device == "cuda"
        assert fp16 is True

    @patch("torch.cuda.is_available", return_value=False)
    def test_cuda_not_available(self, mock_cuda):
        device, fp16 = detect_device()
        assert device == "cpu"
        assert fp16 is False

    @patch.dict("sys.modules", {"torch": None})
    def test_torch_not_installed(self):
        # If torch import fails, should fallback to CPU
        # We need to force ImportError
        import sys
        original = sys.modules.get("torch")
        sys.modules["torch"] = None  # type: ignore
        try:
            # Re-import to trigger the path
            from importlib import reload
            from transcriber import utils
            reload(utils)
            device, fp16 = utils.detect_device()
            assert device == "cpu"
            assert fp16 is False
        finally:
            if original is not None:
                sys.modules["torch"] = original
            else:
                del sys.modules["torch"]


class TestIsSupportedFile:
    @pytest.mark.parametrize("filename", [
        "video.mp4", "audio.mp3", "sound.wav", "track.m4a",
        "podcast.ogg", "music.flac", "clip.webm", "movie.mkv",
        "film.avi", "recording.mov",
    ])
    def test_supported(self, filename):
        assert is_supported_file(filename) is True

    @pytest.mark.parametrize("filename", [
        "document.pdf", "image.png", "text.txt", "script.py",
        "archive.zip", "noextension",
    ])
    def test_unsupported(self, filename):
        assert is_supported_file(filename) is False

    def test_case_insensitive(self):
        assert is_supported_file("VIDEO.MP4") is True
        assert is_supported_file("Audio.Mp3") is True

    def test_supported_extensions_not_empty(self):
        assert len(SUPPORTED_EXTENSIONS) > 0


class TestGetFfmpegVersion:
    @patch("transcriber.utils.check_ffmpeg", return_value=True)
    @patch("subprocess.run")
    def test_returns_version_string(self, mock_run, mock_check):
        from transcriber.utils import get_ffmpeg_version

        mock_run.return_value.stdout = "ffmpeg version 6.0 Copyright (c) ...\nmore lines"
        result = get_ffmpeg_version()
        assert result == "ffmpeg version 6.0 Copyright (c) ..."

    @patch("transcriber.utils.check_ffmpeg", return_value=False)
    def test_returns_none_when_no_ffmpeg(self, mock_check):
        from transcriber.utils import get_ffmpeg_version

        assert get_ffmpeg_version() is None

    @patch("transcriber.utils.check_ffmpeg", return_value=True)
    @patch("subprocess.run", side_effect=OSError("exec failed"))
    def test_returns_none_on_oserror(self, mock_run, mock_check):
        from transcriber.utils import get_ffmpeg_version

        assert get_ffmpeg_version() is None

    @patch("transcriber.utils.check_ffmpeg", return_value=True)
    @patch("subprocess.run", side_effect=__import__("subprocess").TimeoutExpired(cmd="ffmpeg", timeout=5))
    def test_returns_none_on_timeout(self, mock_run, mock_check):
        from transcriber.utils import get_ffmpeg_version

        assert get_ffmpeg_version() is None
