"""Tests for the FastAPI endpoints (sync + async job API)."""
import io
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_healthcheck():
    r = client.get("/healthcheck")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_readiness():
    r = client.get("/readiness")
    assert r.status_code == 200
    assert r.json() == {"status": "ready"}


def test_upload_rejects_non_zip():
    r = client.post("/upload", files={"zip_file": ("foo.txt", b"not a zip", "text/plain")})
    assert r.status_code == 400


def test_upload_rejects_invalid_style(sample_zip_bytes):
    r = client.post(
        "/upload",
        files={"zip_file": ("s.zip", sample_zip_bytes, "application/zip")},
        data={"style": "rainbow"},
    )
    assert r.status_code == 400
    assert "Invalid style" in r.json()["detail"]


def test_sync_upload_returns_zip(sample_zip_bytes):
    r = client.post(
        "/upload",
        files={"zip_file": ("s.zip", sample_zip_bytes, "application/zip")},
        data={"style": "black", "region": "generic"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/zip"
    # response body should be a valid zip with the same number of images
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        assert len(zf.namelist()) == 3


def test_async_job_flow(sample_zip_bytes):
    # submit
    r = client.post(
        "/jobs",
        files={"zip_file": ("s.zip", sample_zip_bytes, "application/zip")},
        data={"style": "blur", "region": "generic"},
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    # poll until done (TestClient runs background tasks after the response)
    status = None
    for _ in range(30):
        sr = client.get(f"/jobs/{job_id}")
        assert sr.status_code == 200
        status = sr.json()["status"]
        if status in ("done", "failed"):
            break
        time.sleep(1)
    assert status == "done", f"job ended in status {status}"

    # download
    dr = client.get(f"/jobs/{job_id}/result")
    assert dr.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dr.content)) as zf:
        assert len(zf.namelist()) == 3


def test_job_not_found():
    r = client.get("/jobs/does-not-exist")
    assert r.status_code == 404


def test_job_result_not_found():
    r = client.get("/jobs/does-not-exist/result")
    assert r.status_code == 404
