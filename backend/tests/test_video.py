"""Tests for the video module (probe, validation, extraction, reassembly)."""
import os

import pytest

import video


def test_is_video():
    assert video.is_video("clip.mp4")
    assert video.is_video("MOVIE.MOV")
    assert video.is_video("a.webm")
    assert not video.is_video("frames.zip")
    assert not video.is_video("photo.jpg")
    assert not video.is_video("noext")


def test_probe_and_validate(tmp_path, sample_video_bytes):
    path = tmp_path / "clip.mp4"
    path.write_bytes(sample_video_bytes)
    info = video.probe_video(str(path))
    assert info["width"] == 320 and info["height"] == 240
    assert info["has_audio"] is True
    assert 1.5 < info["duration"] < 2.5
    assert info["fps"] > 0
    video.validate_video(info)  # within limits -> no raise


def test_validate_rejects_long_video():
    info = {"duration": video.MAX_VIDEO_SECONDS + 1, "width": 100, "height": 100}
    with pytest.raises(video.VideoError, match="too long"):
        video.validate_video(info)


def test_validate_rejects_large_resolution():
    info = {"duration": 1, "width": 10000, "height": 10000}
    with pytest.raises(video.VideoError, match="resolution"):
        video.validate_video(info)


def test_extract_and_reassemble_roundtrip(tmp_path, sample_video_bytes):
    src = tmp_path / "clip.mp4"
    src.write_bytes(sample_video_bytes)
    frames_dir = tmp_path / "frames"
    out = tmp_path / "out.mp4"

    info = video.probe_video(str(src))
    n = video.extract_frames(str(src), str(frames_dir))
    assert n > 0
    assert all(f.endswith(".png") for f in os.listdir(frames_dir))

    # Reassemble straight from the extracted frames (no redaction needed here)
    video.reassemble_video(str(frames_dir), str(src), str(out), info["fps"])
    assert out.exists() and out.stat().st_size > 0
    out_info = video.probe_video(str(out))
    assert out_info["has_audio"] is True
    assert abs(out_info["duration"] - info["duration"]) < 1.0


def test_probe_rejects_non_video(tmp_path):
    bad = tmp_path / "not_a_video.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(video.VideoError):
        video.probe_video(str(bad))
