from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Form, Request
import os, zipfile, shutil, requests
from fastapi.responses import FileResponse, HTMLResponse
from io import BytesIO
import time
import asyncio
import uuid
from urllib.parse import urlparse
import httpx
import multiprocessing
import concurrent.futures
from contextlib import asynccontextmanager
import pstats
from io import StringIO

from Presidio import redact_ThreadPool, redact_ThreadPool_v2, redact_ThreadPool_v3, redact_worker_pool, redact_process_pool
from Presidio import process_image, process_image_v2

# worker_pool = None
# def create_worker_pool():
#     global worker_pool
#     worker_pool = multiprocessing.Pool(processes=os.cpu_count())
# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     loop = asyncio.get_event_loop()
#     await loop.run_in_executor(None, create_worker_pool)
#     yield
#     worker_pool.close()
#     worker_pool.join()

app = FastAPI(
    # lifespan=lifespan,
    title="DS PII Masking service for Alfred",
    description = '''
    This service is used to redact PII information from screenshots taken by the Alfred SDK

    ## Main endpoints:

    * GET /latencycheck - Checks the latency of the service by uploading a sample zip file containing 60 images

    * POST /upload - To directly send a zipfile containing images to be redacted
        * zip_file - The zipfile containing images to be redacted
        * use_face_detection (default: False) - To enable face detection (slower) - send as a form parameter

    * POST /upload_url - To send a presigned S3 URL containing a zipfile to be redacted
        * get_url - Presigned S3 URL to download the zipfile
        * put_url - Presigned S3 URL to upload the redacted zipfile
        * use_face_detection (default: False) - To enable face detection (slower) - send in the JSON body
    ''',
    version="2.0",
    contact={"name": "Karthik Balaji"}
)

executor = concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count())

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
        response = await upload(zip_file, background_tasks, use_face_detection=False)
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
async def upload(zip_file: UploadFile, background_tasks: BackgroundTasks, use_face_detection: bool = Form(False)):

    try:
        start_time = time.time()
        if not zip_file.filename.endswith('.zip'):
            raise HTTPException(status_code=400, detail='Invalid file type')

        # Create directories and extract zip file
        frames_dir = f"frames_{uuid.uuid4().hex[:8]}"
        redacted_frames_dir = f"redacted_{frames_dir}"
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(redacted_frames_dir, exist_ok=True)
        os.makedirs(f"master_{frames_dir}", exist_ok=True)
        with zipfile.ZipFile(BytesIO(await zip_file.read()), 'r') as zip_ref:
            zip_ref.extractall(frames_dir)
        
        # Process the frames
        ##########
        # await async_redact_ThreadPool_v3(frames_dir, redacted_frames_dir, use_face_detection)
        ##########
        # global worker_pool
        # tasks = [(image_path, frames_dir, redacted_frames_dir, use_face_detection) for image_path in os.listdir(frames_dir)]
        # worker_pool.starmap(process_image, tasks)
        ##########
        # global worker_pool
        # loop = asyncio.get_event_loop()
        # tasks = [(image_path, frames_dir, redacted_frames_dir, use_face_detection) for image_path in os.listdir(frames_dir)]
        # await loop.run_in_executor(None, worker_pool.starmap, process_image, tasks)
        ##########
        # global worker_pool
        # await redact_worker_pool(frames_dir, redacted_frames_dir, use_face_detection, worker_pool)
        ##########
        await redact_process_pool(frames_dir, redacted_frames_dir, use_face_detection, executor)


        redacted_zip_filename = zip_file.filename.replace('.zip', '_redacted.zip')
        with zipfile.ZipFile(redacted_zip_filename, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zip_out:
            for file in os.listdir(redacted_frames_dir):
                file_path = os.path.join(redacted_frames_dir, file)
                zip_out.write(file_path, arcname=file)
        output = FileResponse(redacted_zip_filename, media_type='application/zip')
        output.headers["Content-Disposition"] = f"attachment; filename={redacted_zip_filename}"
        return output
    
    except Exception as e:
        return {"error": str(e)}
    finally:
        end_time = time.time()
        print(f"Processed {zip_file.filename} in {end_time - start_time:.2f} seconds")
        shutil.rmtree(frames_dir)
        shutil.rmtree(redacted_frames_dir)
        shutil.rmtree(f"master_{frames_dir}")
        background_tasks.add_task(os.remove, redacted_zip_filename)

    
from pydantic import BaseModel
class URL(BaseModel):
    get_url: str
    put_url: str
    use_face_detection: bool = False

@app.post("/upload_url")
async def upload_url(request: URL, background_tasks: BackgroundTasks):
    
    try:
        # Download zip file
        url = request.get_url
        r = requests.get(url, allow_redirects=True)
        zip_filename = urlparse(url).path.lstrip('/')
        open(zip_filename, 'wb').write(r.content)
        
        frames_dir = f"frames_{uuid.uuid4().hex[:8]}"
        redacted_frames_dir = f"redacted_{frames_dir}"
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(redacted_frames_dir, exist_ok=True)
        os.makedirs(f"master_{frames_dir}", exist_ok=True)
        with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
            zip_ref.extractall(frames_dir)
        
        use_face_detection = request.use_face_detection
        # Process the frames
        ##########
        # await redact_ThreadPool_v3(frames_dir, redacted_frames_dir, use_face_detection)
        ##########
        await redact_process_pool(frames_dir, redacted_frames_dir, use_face_detection, executor)
        
        redacted_zip_filename = zip_filename.replace('.zip', '_redacted.zip')
        with zipfile.ZipFile(redacted_zip_filename, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zip_out:
            for file in os.listdir(redacted_frames_dir):
                file_path = os.path.join(redacted_frames_dir, file)
                zip_out.write(file_path, arcname=file)
        
        put_url = request.put_url
        s3_response = requests.put(put_url, data=open(redacted_zip_filename, 'rb').read())
        return {"s3_response": str(s3_response.status_code) + ' ' + str(s3_response.reason)}
    
    except Exception as e:
        return {"error": str(e)}
    finally:
        shutil.rmtree(frames_dir)
        shutil.rmtree(redacted_frames_dir)
        shutil.rmtree(f"master_{frames_dir}")
        background_tasks.add_task(os.remove, zip_filename)
        background_tasks.add_task(os.remove, redacted_zip_filename)

@app.get("/stats")
async def get_stats():
    profile_files = [f for f in os.listdir('.') if f.endswith('.prof')]
    if not profile_files:
        return {"message": "No profile files found"}
    
    # Prepare HTML response
    html_output = f"<link href='https://fonts.googleapis.com/css?family=Titillium Web' rel='stylesheet'> \
                    <style> body {{font-family: 'Titillium Web'; }} </style>"
    try:
        for profile_file in profile_files:
            stats = pstats.Stats(profile_file)
            output = StringIO()
            stats.stream = output
            stats.strip_dirs().sort_stats('cumulative').print_stats(10)

            html_output += f"<h2>{profile_file} Profiling Results:</h2> \
                            <pre>{output.getvalue()}</pre>"
    except Exception as e:
        return {"message": str(e)}
    return HTMLResponse(content=html_output, status_code=200)

########## Unused endpoints ##########

# from fastapi.staticfiles import StaticFiles
# current_directory = os.path.dirname(os.path.realpath(__file__))
# app.mount("/static", StaticFiles(directory=current_directory), name="static")

# @app.get("/stats_v2")
async def get_stats_v2():
    profile_files = [f for f in os.listdir('.') if f.endswith('.prof')]
    if not profile_files:
        return {"message": "No profile files found"}
    
    for f in profile_files:
        os.system(f"flameprof {f} > {f.replace('.prof', '.svg')}")
    
    return HTMLResponse(content=''.join([f"<img src='/static/{f}' width='100%'>" for f in os.listdir('.') if f.endswith('.svg')]), status_code=200)

def handle_request(args):
    zip_file, use_face_detection = args
    frames_dir = f"frames_{uuid.uuid4().hex[:8]}"
    redacted_frames_dir = f"redacted_{frames_dir}"
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(redacted_frames_dir, exist_ok=True)
    os.makedirs(f"master_{frames_dir}", exist_ok=True)
    with zipfile.ZipFile(BytesIO(zip_file.file.read()), 'r') as zip_ref:
        zip_ref.extractall(frames_dir)

    with concurrent.futures.ThreadPoolExecutor() as executor:
        image_paths = os.listdir(frames_dir)
        futures = [executor.submit(process_image, image_path, frames_dir, redacted_frames_dir, use_face_detection) for image_path in image_paths]
        concurrent.futures.wait(futures)
    
    redacted_zipfile = zip_file.filename.replace('.zip', '_redacted.zip')
    with zipfile.ZipFile(redacted_zipfile, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zip_out:
        for file in os.listdir(redacted_frames_dir):
            file_path = os.path.join(redacted_frames_dir, file)
            zip_out.write(file_path, arcname=file)

    return redacted_zipfile, frames_dir

# @app.post("/upload_MP")
async def upload_MP(zip_file: UploadFile, background_tasks: BackgroundTasks, use_face_detection: bool = Form(False)):
    try:
        global worker_pool
        args = (zip_file, use_face_detection)
        # redacted_zipfile, frames_dir = worker_pool.apply(handle_request, args=(zip_file, use_face_detection))
        redacted_zipfile, frames_dir = await asyncio.gather(asyncio.get_running_loop().run_in_executor(None, worker_pool.apply, handle_request, args))
        return FileResponse(redacted_zipfile, media_type='application/zip')
    finally:
        shutil.rmtree(frames_dir)
        shutil.rmtree(f"redacted_{frames_dir}")
        shutil.rmtree(f"master_{frames_dir}")
        background_tasks.add_task(os.remove, redacted_zipfile)

# @app.post("/upload_sync")
def upload_sync(zip_file: UploadFile, background_tasks: BackgroundTasks, use_face_detection: bool = Form(False)):
    if not zip_file.filename.endswith('.zip'):
        raise HTTPException(status_code=400, detail='Invalid file type')
    
    # Create directories
    frames_dir = f"frames_{uuid.uuid4().hex[:8]}"
    redacted_frames_dir = f"redacted_{frames_dir}"
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(redacted_frames_dir, exist_ok=True)
    os.makedirs(f"master_{frames_dir}", exist_ok=True)

    # Extract zip file
    with zipfile.ZipFile(BytesIO(zip_file.file.read()), 'r') as zip_ref:
        zip_ref.extractall(frames_dir)

    # delete any unnecessary files like .DS_Store, MACOSX, etc.
    for file in os.listdir(frames_dir):
        if file.startswith('.'):
            os.remove(os.path.join(frames_dir, file))
        if 'MACOSX' in file:
            shutil.rmtree(os.path.join(frames_dir, file))

    # Process the frames
    res = redact_ThreadPool(frames_dir, redacted_frames_dir, use_face_detection)

    redacted_zip_filename = zip_file.filename.replace('.zip', '_redacted.zip')
    with zipfile.ZipFile(redacted_zip_filename, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zip_out:
        for file in os.listdir(redacted_frames_dir):
            file_path = os.path.join(redacted_frames_dir, file)
            zip_out.write(file_path, arcname=file)

    output = FileResponse(redacted_zip_filename, media_type='application/zip')
    output.headers["Content-Disposition"] = f"attachment; filename={redacted_zip_filename}"
    return output


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)