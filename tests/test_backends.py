"""Tests for transcriber.backends module."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from transcriber.backends import (
    Segment,
    TranscriptionResult,
    WhisperBackend,
    FasterWhisperBackend,
    get_backend,
    WHISPER_MODELS,
)


class TestSegment:
    def test_creation(self):
        seg = Segment(start=1.0, end=2.5, text="hello")
        assert seg.start == 1.0
        assert seg.end == 2.5
        assert seg.text == "hello"

    def test_equality(self):
        a = Segment(start=0, end=1, text="x")
        b = Segment(start=0, end=1, text="x")
        assert a == b


class TestTranscriptionResult:
    def test_creation(self):
        segs = [Segment(0, 1, "hi")]
        result = TranscriptionResult(segments=segs, language="en")
        assert result.language == "en"
        assert result.duration is None
        assert len(result.segments) == 1

    def test_with_duration(self):
        result = TranscriptionResult(segments=[], language="ru", duration=120.5)
        assert result.duration == 120.5


class TestWhisperBackend:
    @patch("whisper.load_model")
    def test_transcribe(self, mock_load_model):
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "segments": [
                {"start": 0.0, "end": 1.5, "text": " Hello "},
                {"start": 1.5, "end": 3.0, "text": " World "},
            ],
            "language": "en",
        }
        mock_load_model.return_value = mock_model

        backend = WhisperBackend()
        result = backend.transcribe(Path("test.mp4"), model_name="tiny")

        assert result.language == "en"
        assert len(result.segments) == 2
        assert result.segments[0].text == "Hello"  # stripped
        assert result.segments[1].text == "World"

    @patch("whisper.load_model")
    def test_reuses_model(self, mock_load_model):
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "segments": [],
            "language": "en",
        }
        mock_load_model.return_value = mock_model

        backend = WhisperBackend()
        backend.transcribe(Path("a.mp4"), model_name="small")
        backend.transcribe(Path("b.mp4"), model_name="small")

        # Model loaded only once
        assert mock_load_model.call_count == 1

    @patch("whisper.load_model")
    def test_reloads_on_model_change(self, mock_load_model):
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "segments": [],
            "language": "en",
        }
        mock_load_model.return_value = mock_model

        backend = WhisperBackend()
        backend.transcribe(Path("a.mp4"), model_name="tiny")
        backend.transcribe(Path("b.mp4"), model_name="small")

        assert mock_load_model.call_count == 2


class TestFasterWhisperBackend:
    @patch("faster_whisper.WhisperModel")
    def test_transcribe(self, mock_model_class):
        mock_seg1 = MagicMock()
        mock_seg1.start = 0.0
        mock_seg1.end = 2.0
        mock_seg1.text = " Test "

        mock_info = MagicMock()
        mock_info.language = "ru"
        mock_info.duration = 10.0

        mock_instance = MagicMock()
        mock_instance.transcribe.return_value = ([mock_seg1], mock_info)
        mock_model_class.return_value = mock_instance

        backend = FasterWhisperBackend()
        result = backend.transcribe(Path("test.wav"), model_name="small")

        assert result.language == "ru"
        assert result.duration == 10.0
        assert len(result.segments) == 1
        assert result.segments[0].text == "Test"


class TestIsAvailable:
    @patch.dict("sys.modules", {"whisper": None})
    def test_whisper_not_available(self):
        backend = WhisperBackend()
        assert backend.is_available() is False

    @patch.dict("sys.modules", {"faster_whisper": None})
    def test_faster_whisper_not_available(self):
        backend = FasterWhisperBackend()
        assert backend.is_available() is False


class TestGetBackend:
    def test_auto_returns_backend(self):
        backend = get_backend("auto")
        assert backend is not None

    def test_whisper_explicit(self):
        backend = get_backend("whisper")
        assert isinstance(backend, WhisperBackend)

    def test_faster_whisper_explicit(self):
        backend = get_backend("faster-whisper")
        assert isinstance(backend, FasterWhisperBackend)

    @patch.object(FasterWhisperBackend, "is_available", return_value=False)
    @patch.object(WhisperBackend, "is_available", return_value=False)
    def test_no_backend_raises(self, mock_w, mock_fw):
        with pytest.raises(ImportError, match="No transcription backend"):
            get_backend("auto")

    @patch.object(FasterWhisperBackend, "is_available", return_value=False)
    def test_faster_whisper_not_installed_raises(self, mock_fw):
        with pytest.raises(ImportError, match="faster-whisper is not installed"):
            get_backend("faster-whisper")

    @patch.object(WhisperBackend, "is_available", return_value=False)
    def test_whisper_not_installed_raises(self, mock_w):
        with pytest.raises(ImportError, match="openai-whisper is not installed"):
            get_backend("whisper")

    @patch.object(FasterWhisperBackend, "is_available", return_value=False)
    @patch.object(WhisperBackend, "is_available", return_value=True)
    def test_auto_fallback_to_whisper(self, mock_w, mock_fw):
        backend = get_backend("auto")
        assert isinstance(backend, WhisperBackend)


class TestWhisperModels:
    def test_contains_expected(self):
        assert "tiny" in WHISPER_MODELS
        assert "base" in WHISPER_MODELS
        assert "small" in WHISPER_MODELS
        assert "medium" in WHISPER_MODELS
        assert "large" in WHISPER_MODELS
