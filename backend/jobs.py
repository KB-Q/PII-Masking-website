"""In-process async job store for the PII masking service.

This provides a submit -> poll -> download job model so long-running redaction
work (large batches, and eventually video) doesn't hold an HTTP connection open
for its full duration.

Scope note: this is a LOCAL, single-process implementation:
  - the job registry is an in-memory dict (does not survive a restart and is
    not shared across worker processes / hosts)
  - artifacts live on the local filesystem under JOBS_DIR

Both are intentionally hidden behind the JobStore / file-path interface so
Phase 5 can swap in a durable queue (Redis/RQ or SQS) and object storage
(S3/R2 + presigned URLs) without changing the API layer.
"""
import asyncio
import logging
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

JOBS_DIR = os.getenv("JOBS_DIR", "jobs_data")
# How long to keep finished jobs + artifacts before they're eligible for cleanup
JOB_TTL_SECONDS = int(os.getenv("JOB_TTL_SECONDS", str(60 * 60)))  # 1 hour


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Job:
    id: str
    status: JobStatus = JobStatus.QUEUED
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    input_kind: str = "images"          # "images" (zip) or "video"
    total_images: Optional[int] = None  # frame count for either kind
    error: Optional[str] = None
    # Filesystem paths + result content type (server-internal; not all returned)
    input_path: Optional[str] = None
    result_path: Optional[str] = None
    result_media_type: str = "application/zip"
    result_filename: Optional[str] = None

    def public_dict(self):
        """Status payload safe to return to clients (no internal paths)."""
        return {
            "job_id": self.id,
            "status": self.status.value,
            "input_kind": self.input_kind,
            "total_images": self.total_images,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class JobStore:
    """Thread/async-safe in-memory job registry with on-disk artifacts."""

    def __init__(self, base_dir=JOBS_DIR):
        self.base_dir = base_dir
        self._jobs: dict[str, Job] = {}
        self._lock = asyncio.Lock()
        os.makedirs(self.base_dir, exist_ok=True)

    def job_dir(self, job_id):
        return os.path.join(self.base_dir, job_id)

    async def create(self) -> Job:
        job_id = uuid.uuid4().hex
        async with self._lock:
            job = Job(id=job_id)
            os.makedirs(self.job_dir(job_id), exist_ok=True)
            self._jobs[job_id] = job
            return job

    async def get(self, job_id) -> Optional[Job]:
        async with self._lock:
            return self._jobs.get(job_id)

    async def update(self, job_id, **changes) -> Optional[Job]:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            for k, v in changes.items():
                setattr(job, k, v)
            job.updated_at = time.time()
            return job

    async def cleanup_expired(self):
        """Delete jobs (and their artifacts) older than JOB_TTL_SECONDS."""
        now = time.time()
        async with self._lock:
            expired = [jid for jid, j in self._jobs.items()
                       if now - j.updated_at > JOB_TTL_SECONDS]
            for jid in expired:
                shutil.rmtree(self.job_dir(jid), ignore_errors=True)
                self._jobs.pop(jid, None)
        if expired:
            logger.info("Cleaned up %d expired job(s)", len(expired))
        return len(expired)
