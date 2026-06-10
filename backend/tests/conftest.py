"""Shared pytest fixtures for the PII masking backend tests."""
import glob
import io
import os
import zipfile

import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES_DIR = os.path.join(os.path.dirname(BACKEND_DIR), "samples")


def _sample_images(n=3):
    imgs = sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.jpeg"))) + \
           sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.jpg")))
    assert imgs, f"no sample images found in {SAMPLES_DIR}"
    return imgs[:n]


@pytest.fixture(scope="session")
def sample_image_path():
    """Path to a single sample image (a KYC-style screenshot with text PII)."""
    return _sample_images(1)[0]


@pytest.fixture
def sample_zip_bytes():
    """An in-memory zip containing a few sample images, as bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in _sample_images(3):
            zf.write(p, arcname=os.path.basename(p))
    buf.seek(0)
    return buf.getvalue()


@pytest.fixture(scope="session")
def sample_video_bytes(tmp_path_factory):
    """A tiny synthetic test video (with audio) generated via ffmpeg.

    Skips the test if ffmpeg isn't installed.
    """
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    out = tmp_path_factory.mktemp("video") / "clip.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        pytest.skip(f"ffmpeg could not generate test video: {proc.stderr[:200]}")
    return out.read_bytes()
