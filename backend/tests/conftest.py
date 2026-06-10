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
