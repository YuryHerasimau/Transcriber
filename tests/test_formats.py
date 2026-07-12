"""Tests for transcriber.formats module."""

import json
from pathlib import Path

import pytest

from transcriber.backends import Segment, TranscriptionResult
from transcriber.formats import (
    write_srt,
    write_vtt,
    write_txt,
    write_json,
    write_tsv,
    write_output,
    SUPPORTED_FORMATS,
    FORMAT_EXTENSIONS,
)


@pytest.fixture
def sample_segments():
    return [
        Segment(start=0.0, end=2.5, text="Hello world"),
        Segment(start=2.5, end=5.0, text="This is a test"),
        Segment(start=5.0, end=8.123, text="Third segment here"),
    ]


@pytest.fixture
def sample_result(sample_segments):
    return TranscriptionResult(
        segments=sample_segments,
        language="en",
        duration=8.123,
    )


class TestWriteSrt:
    def test_basic_output(self, tmp_path, sample_segments):
        out = tmp_path / "test.srt"
        write_srt(sample_segments, out)

        content = out.read_text(encoding="utf-8")
        lines = content.strip().split("\n")

        # First segment
        assert lines[0] == "1"
        assert lines[1] == "00:00:00,000 --> 00:00:02,500"
        assert lines[2] == "Hello world"

        # Second segment
        assert lines[4] == "2"
        assert lines[5] == "00:00:02,500 --> 00:00:05,000"
        assert lines[6] == "This is a test"

    def test_empty_segments(self, tmp_path):
        out = tmp_path / "empty.srt"
        write_srt([], out)
        assert out.read_text(encoding="utf-8") == ""

    def test_encoding_utf8(self, tmp_path):
        segments = [Segment(start=0, end=1, text="Привет мир")]
        out = tmp_path / "utf8.srt"
        write_srt(segments, out)
        content = out.read_text(encoding="utf-8")
        assert "Привет мир" in content


class TestWriteVtt:
    def test_has_webvtt_header(self, tmp_path, sample_segments):
        out = tmp_path / "test.vtt"
        write_vtt(sample_segments, out)
        content = out.read_text(encoding="utf-8")
        assert content.startswith("WEBVTT\n\n")

    def test_uses_dot_separator(self, tmp_path, sample_segments):
        out = tmp_path / "test.vtt"
        write_vtt(sample_segments, out)
        content = out.read_text(encoding="utf-8")
        # VTT uses dots, not commas
        assert "00:00:00.000 --> 00:00:02.500" in content

    def test_segment_content(self, tmp_path, sample_segments):
        out = tmp_path / "test.vtt"
        write_vtt(sample_segments, out)
        content = out.read_text(encoding="utf-8")
        assert "Hello world" in content
        assert "This is a test" in content


class TestWriteTxt:
    def test_plain_text_no_timestamps(self, tmp_path, sample_segments):
        out = tmp_path / "test.txt"
        write_txt(sample_segments, out)
        content = out.read_text(encoding="utf-8")

        assert "Hello world\n" in content
        assert "This is a test\n" in content
        # No timestamps
        assert "-->" not in content
        assert "00:00" not in content

    def test_empty(self, tmp_path):
        out = tmp_path / "empty.txt"
        write_txt([], out)
        assert out.read_text(encoding="utf-8") == ""


class TestWriteJson:
    def test_valid_json(self, tmp_path, sample_segments, sample_result):
        out = tmp_path / "test.json"
        write_json(sample_segments, out, sample_result)
        data = json.loads(out.read_text(encoding="utf-8"))

        assert data["language"] == "en"
        assert data["duration"] == 8.123
        assert len(data["segments"]) == 3

    def test_segment_structure(self, tmp_path, sample_segments, sample_result):
        out = tmp_path / "test.json"
        write_json(sample_segments, out, sample_result)
        data = json.loads(out.read_text(encoding="utf-8"))

        seg = data["segments"][0]
        assert seg["index"] == 1
        assert seg["start"] == 0.0
        assert seg["end"] == 2.5
        assert seg["text"] == "Hello world"

    def test_without_result(self, tmp_path, sample_segments):
        out = tmp_path / "test.json"
        write_json(sample_segments, out, None)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["language"] == "unknown"
        assert "duration" not in data

    def test_unicode_preserved(self, tmp_path):
        segments = [Segment(start=0, end=1, text="Мир данных")]
        out = tmp_path / "test.json"
        write_json(segments, out, None)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["segments"][0]["text"] == "Мир данных"


class TestWriteTsv:
    def test_has_header(self, tmp_path, sample_segments):
        out = tmp_path / "test.tsv"
        write_tsv(sample_segments, out)
        content = out.read_text(encoding="utf-8")
        first_line = content.split("\n")[0]
        assert first_line == "start\tend\ttext"

    def test_tab_separated(self, tmp_path, sample_segments):
        out = tmp_path / "test.tsv"
        write_tsv(sample_segments, out)
        lines = out.read_text(encoding="utf-8").strip().split("\n")

        # Data line
        parts = lines[1].split("\t")
        assert len(parts) == 3
        assert parts[0] == "0.000"
        assert parts[1] == "2.500"
        assert parts[2] == "Hello world"


class TestWriteOutput:
    def test_sets_correct_extension(self, tmp_path, sample_segments, sample_result):
        base = tmp_path / "test"
        write_output(sample_segments, base, "vtt", result=sample_result)
        assert (tmp_path / "test.vtt").exists()

    def test_unsupported_format_raises(self, tmp_path, sample_segments):
        with pytest.raises(ValueError, match="Unsupported format"):
            write_output(sample_segments, tmp_path / "test", "xml")

    @pytest.mark.parametrize("fmt", SUPPORTED_FORMATS)
    def test_all_formats_write_file(self, tmp_path, sample_segments, sample_result, fmt):
        base = tmp_path / "output"
        write_output(sample_segments, base, fmt, result=sample_result)
        expected = tmp_path / f"output{FORMAT_EXTENSIONS[fmt]}"
        assert expected.exists()
        assert expected.stat().st_size > 0
