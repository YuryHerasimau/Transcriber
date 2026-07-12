"""Tests for CLI argument parsing and batch file collection."""

from pathlib import Path
from unittest.mock import patch

import pytest

from cli import collect_input_files, main


class TestCollectInputFiles:
    def test_single_file(self, tmp_path):
        f = tmp_path / "test.mp4"
        f.touch()
        files = collect_input_files(f)
        assert files == [f]

    def test_directory_collects_media(self, tmp_path):
        (tmp_path / "a.mp4").touch()
        (tmp_path / "b.mp3").touch()
        (tmp_path / "c.wav").touch()
        (tmp_path / "ignore.txt").touch()
        (tmp_path / "ignore.pdf").touch()

        files = collect_input_files(tmp_path)
        names = [f.name for f in files]

        assert "a.mp4" in names
        assert "b.mp3" in names
        assert "c.wav" in names
        assert "ignore.txt" not in names
        assert "ignore.pdf" not in names

    def test_directory_sorted(self, tmp_path):
        (tmp_path / "c.mp4").touch()
        (tmp_path / "a.mp4").touch()
        (tmp_path / "b.mp4").touch()

        files = collect_input_files(tmp_path)
        names = [f.name for f in files]
        assert names == ["a.mp4", "b.mp4", "c.mp4"]

    def test_empty_directory(self, tmp_path):
        files = collect_input_files(tmp_path)
        assert files == []

    def test_nonexistent_path(self, tmp_path):
        files = collect_input_files(tmp_path / "does_not_exist.mp4")
        assert files == []

    def test_all_supported_extensions(self, tmp_path):
        from transcriber.utils import SUPPORTED_EXTENSIONS
        for ext in SUPPORTED_EXTENSIONS:
            (tmp_path / f"test{ext}").touch()

        files = collect_input_files(tmp_path)
        assert len(files) == len(SUPPORTED_EXTENSIONS)


class TestMainDryRun:
    @patch("cli.check_ffmpeg", return_value=True)
    def test_dry_run_single_file(self, mock_ffmpeg, tmp_path, capsys):
        f = tmp_path / "test.mp4"
        f.touch()

        with patch("sys.argv", ["cli.py", str(f), "--dry-run"]):
            ret = main()

        assert ret == 0
        captured = capsys.readouterr()
        assert "test.mp4" in captured.out
        assert "Would transcribe 1 file" in captured.out

    @patch("cli.check_ffmpeg", return_value=True)
    def test_dry_run_directory(self, mock_ffmpeg, tmp_path, capsys):
        (tmp_path / "a.mp4").touch()
        (tmp_path / "b.wav").touch()

        with patch("sys.argv", ["cli.py", str(tmp_path), "--dry-run"]):
            ret = main()

        assert ret == 0
        captured = capsys.readouterr()
        assert "2 file(s)" in captured.out


class TestMainErrors:
    def test_no_files_found(self, tmp_path, capsys):
        with patch("sys.argv", ["cli.py", str(tmp_path / "ghost.mp4")]):
            ret = main()

        assert ret == 1
        captured = capsys.readouterr()
        assert "no supported files found" in captured.err

    @patch("cli.check_ffmpeg", return_value=False)
    def test_no_ffmpeg(self, mock_ffmpeg, tmp_path, capsys):
        f = tmp_path / "test.mp4"
        f.touch()

        with patch("sys.argv", ["cli.py", str(f)]):
            ret = main()

        assert ret == 1
        captured = capsys.readouterr()
        assert "FFmpeg not found" in captured.err
