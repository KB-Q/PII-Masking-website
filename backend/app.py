from fastapi import FastAPI, UploadFile, HTTPException, BackgroundTasks, Form
import os, zipfile, shutil, requests
import logging
from fastapi.responses import FileResponse
from io import BytesIO
from pydantic import BaseModel
import time
import uuid
from urllib.parse import urlparse
import concurrent.futures

from Presidio import redact_process_pool, REDACT_BLACK, REDACT_BLUR, REDACT_PIXELATE
from jobs import JobStore, JobStatus
import video

logger = logging.getLogger(__name__)

VALID_STYLES = {REDACT_BLACK, REDACT_BLUR, REDACT_PIXELATE}

app = FastAPI(
    title="PII Masking Service",
    description='''
    This service redacts personally identifiable information (PII) from images.

    ## Main endpoints:

    * GET /latencycheck - Checks the latency of the service by uploading a sample zip file containing 60 images

    * POST /upload - To directly send a zipfile containing images to be redacted
        * zip_file - The zipfile containing images to be redacted
        * style (default: black) - Redaction style: black | blur | pixelate
        * region (default: server default) - Detection preset: generic | india_kyc

    * POST /upload_url - To send a presigned S3 URL containing a zipfile to be redacted
        * get_url - Presigned S3 URL to download the zipfile
        * put_url - Presigned S3 URL to upload the redacted zipfile
        * style / region - same as /upload
    ''',
    version="2.0",
)

executor = concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count())
job_store = JobStore()


def _validate_style(style):
    if style is not None and style not in VALID_STYLES:
        raise HTTPException(status_code=400,
                            detail=f"Invalid style '{style}'. Must be one of: {sorted(VALID_STYLES)}")
    return style or REDACT_BLACK


@app.get("/healthcheck")
async def healthcheck():
    return {"status": "ok"}

@app.get("/readiness")
async def readiness():
    return {"status": "ready"}

@app.get("/latencycheck")
async def latencycheck(background_tasks: BackgroundTasks):
    try:
        start_time = time.time()
        zip_file = UploadFile(file=BytesIO(open('sample.zip', 'rb').read()), filename='sample.zip')
        response = await upload(zip_file, background_tasks)
        end_time = time.time()
        if response.status_code == 200:
            return {"status_code": response.status_code,
                    "message": f"sample.zip containing 60 images processed in {end_time - start_time:.2f} seconds via the /upload endpoint"}
        else:
            return {"status_code": response.status_code}
    except Exception as e:
        print(e)
        return {"status": "error", "status_code": None}

@app.post("/upload")
async def upload(zip_file: UploadFile, background_tasks: BackgroundTasks,
                 style: str = Form(REDACT_BLACK), region: str = Form(None)):
    if not zip_file.filename.endswith('.zip'):
        raise HTTPException(status_code=400, detail='Invalid file type')
    style = _validate_style(style)

    start_time = time.time()
    frames_dir = f"frames_{uuid.uuid4().hex[:8]}"
    redacted_frames_dir = f"redacted_{frames_dir}"
    redacted_zip_filename = zip_file.filename.replace('.zip', '_redacted.zip')
    try:
        # Create directories and extract zip file
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(redacted_frames_dir, exist_ok=True)
        with zipfile.ZipFile(BytesIO(await zip_file.read()), 'r') as zip_ref:
            zip_ref.extractall(frames_dir)

        # Process the frames
        await redact_process_pool(frames_dir, redacted_frames_dir, executor, region=region, style=style)

        # Repack the redacted frames
        with zipfile.ZipFile(redacted_zip_filename, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zip_out:
            for file in os.listdir(redacted_frames_dir):
                zip_out.write(os.path.join(redacted_frames_dir, file), arcname=file)

        output = FileResponse(redacted_zip_filename, media_type='application/zip')
        output.headers["Content-Disposition"] = f"attachment; filename={redacted_zip_filename}"
        return output

    except Exception as e:
        return {"error": str(e)}
    finally:
        end_time = time.time()
        print(f"Processed {zip_file.filename} in {end_time - start_time:.2f} seconds")
        shutil.rmtree(frames_dir, ignore_errors=True)
        shutil.rmtree(redacted_frames_dir, ignore_errors=True)
        background_tasks.add_task(os.remove, redacted_zip_filename)


class URL(BaseModel):
    get_url: str
    put_url: str
    style: str = REDACT_BLACK
    region: str = None

@app.post("/upload_url")
async def upload_url(request: URL, background_tasks: BackgroundTasks):
    style = _validate_style(request.style)
    frames_dir = f"frames_{uuid.uuid4().hex[:8]}"
    redacted_frames_dir = f"redacted_{frames_dir}"
    zip_filename = urlparse(request.get_url).path.lstrip('/')
    redacted_zip_filename = zip_filename.replace('.zip', '_redacted.zip')
    try:
        # Download zip file
        r = requests.get(request.get_url, allow_redirects=True)
        with open(zip_filename, 'wb') as f:
            f.write(r.content)

        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(redacted_frames_dir, exist_ok=True)
        with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
            zip_ref.extractall(frames_dir)

        # Process the frames
        await redact_process_pool(frames_dir, redacted_frames_dir, executor,
                                  region=request.region, style=style)

        # Repack the redacted frames
        with zipfile.ZipFile(redacted_zip_filename, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zip_out:
            for file in os.listdir(redacted_frames_dir):
                zip_out.write(os.path.join(redacted_frames_dir, file), arcname=file)

        # Upload the redacted zip to the presigned PUT URL
        with open(redacted_zip_filename, 'rb') as f:
            s3_response = requests.put(request.put_url, data=f.read())
        return {"s3_response": f"{s3_response.status_code} {s3_response.reason}"}

    except Exception as e:
        return {"error": str(e)}
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)
        shutil.rmtree(redacted_frames_dir, ignore_errors=True)
        background_tasks.add_task(os.remove, zip_filename)
        background_tasks.add_task(os.remove, redacted_zip_filename)


# ---------------------------------------------------------------------------
# Async job API: submit -> poll -> download
#
# Preferred path for large batches and (eventually) video, where holding an
# HTTP connection open for the whole job would time out. The heavy work runs
# in a background task; the client polls for status and downloads when done.
# ---------------------------------------------------------------------------

async def _run_job(job_id: str, region, style):
    """Background worker: redact the job's input (zip of images or a video)."""
    job = await job_store.get(job_id)
    if job is None:
        return
    job_dir = job_store.job_dir(job_id)
    frames_dir = os.path.join(job_dir, "frames")
    redacted_frames_dir = os.path.join(job_dir, "redacted")
    try:
        await job_store.update(job_id, status=JobStatus.PROCESSING)
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(redacted_frames_dir, exist_ok=True)

        if job.input_kind == "video":
            result_path = await _process_video_job(job, frames_dir, redacted_frames_dir,
                                                    job_dir, region, style)
        else:
            result_path = await _process_images_job(job, frames_dir, redacted_frames_dir,
                                                     job_dir, region, style)

        await job_store.update(job_id, status=JobStatus.DONE, result_path=result_path)
        logger.info("Job %s done", job_id)
    except Exception as e:
        logger.exception("Job %s failed", job_id)
        await job_store.update(job_id, status=JobStatus.FAILED, error=str(e))
    finally:
        # Remove extracted frames/inputs; keep only the result until TTL.
        shutil.rmtree(frames_dir, ignore_errors=True)
        shutil.rmtree(redacted_frames_dir, ignore_errors=True)
        if job.input_path and os.path.exists(job.input_path):
            os.remove(job.input_path)


async def _process_images_job(job, frames_dir, redacted_frames_dir, job_dir, region, style):
    """Redact a zip of images -> redacted zip."""
    with zipfile.ZipFile(job.input_path, 'r') as zip_ref:
        zip_ref.extractall(frames_dir)
    n_images = len([f for f in os.listdir(frames_dir) if not f.startswith('.')])
    await job_store.update(job.id, total_images=n_images)

    await redact_process_pool(frames_dir, redacted_frames_dir, executor,
                              region=region, style=style)

    result_path = os.path.join(job_dir, "result_redacted.zip")
    with zipfile.ZipFile(result_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zip_out:
        for file in os.listdir(redacted_frames_dir):
            zip_out.write(os.path.join(redacted_frames_dir, file), arcname=file)
    return result_path


async def _process_video_job(job, frames_dir, redacted_frames_dir, job_dir, region, style):
    """Redact a video -> redacted video (extract -> redact frames -> re-encode)."""
    info = video.probe_video(job.input_path)
    video.validate_video(info)

    n_frames = video.extract_frames(job.input_path, frames_dir)
    await job_store.update(job.id, total_images=n_frames)

    await redact_process_pool(frames_dir, redacted_frames_dir, executor,
                              region=region, style=style)

    result_path = os.path.join(job_dir, "result_redacted.mp4")
    video.reassemble_video(redacted_frames_dir, job.input_path, result_path, info["fps"])
    await job_store.update(job.id,
                           result_media_type="video/mp4",
                           result_filename=f"{job.id}_redacted.mp4")
    return result_path


@app.post("/jobs", status_code=202)
async def create_job(file: UploadFile, background_tasks: BackgroundTasks,
                     style: str = Form(REDACT_BLACK), region: str = Form(None)):
    """Submit a redaction job for a zip of images OR a video.

    Returns a job_id immediately (HTTP 202). Poll GET /jobs/{id}, then
    download GET /jobs/{id}/result when status is 'done'.
    """
    filename = file.filename or ""
    if filename.endswith('.zip'):
        input_kind, input_name = "images", "input.zip"
    elif video.is_video(filename):
        input_kind, input_name = "video", "input" + os.path.splitext(filename)[1].lower()
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a .zip of images or a video "
                   f"({', '.join(sorted(video.VIDEO_EXTENSIONS))}).")
    style = _validate_style(style)

    job = await job_store.create()
    input_path = os.path.join(job_store.job_dir(job.id), input_name)
    with open(input_path, 'wb') as f:
        f.write(await file.read())
    await job_store.update(job.id, input_path=input_path, input_kind=input_kind)

    background_tasks.add_task(_run_job, job.id, region, style)
    return {"job_id": job.id, "status": job.status.value, "input_kind": input_kind}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    """Poll job status."""
    job = await job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.public_dict()


@app.get("/jobs/{job_id}/result")
async def get_job_result(job_id: str):
    """Download the redacted result (zip or video) once the job is done."""
    job = await job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status == JobStatus.FAILED:
        raise HTTPException(status_code=500, detail=f"Job failed: {job.error}")
    if job.status != JobStatus.DONE or not job.result_path:
        raise HTTPException(status_code=409, detail=f"Job not ready (status: {job.status.value})")
    filename = job.result_filename or f"{job_id}_redacted.zip"
    return FileResponse(job.result_path, media_type=job.result_media_type, filename=filename)


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
