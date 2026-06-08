from initialize_model import *
print("-------------------- Imports done (in Presidio_app) --------------------")

# face_detection_model = FaceDetectionModel()
# detector = face_detection_model.detector
# predictor = face_detection_model.predictor

# from celery import Celery
# from celery.result import AsyncResult
# celery_app = Celery('tasks', broker='redis://localhost:6379/0', backend='rpc://')
# @celery_app.task
# def process_image_task(image_path, frames_dir, redacted_frames_dir, use_face_detection):
#     return process_image(image_path, frames_dir, redacted_frames_dir, use_face_detection)

def init_thread_local():
    thread_local.detector = dlib.get_frontal_face_detector()
    # thread_local.predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
thread_local = threading.local()

def mask_partial_faces(img):
    """Returns mask, not the masked image"""
    if not hasattr(thread_local, 'detector'):
        init_thread_local()
        print('Initialized thread-local detector')
    detector = thread_local.detector

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    mask = np.ones_like(img) * 255

    for face in faces:
        landmarks = predictor(gray, face)                
        landmarks = np.array([[p.x, p.y] for p in landmarks.parts()])                
        hull = cv2.convexHull(landmarks)                            
        cv2.fillConvexPoly(mask, hull, (0, 0, 0))
    # masked_img = cv2.bitwise_and(img, mask)            
    return mask

def calculate_hash_vertical(image, hash_size=64):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # resized = cv2.resize(gray, (1, hash_size))
    resized = cv2.resize(gray, (1, gray.shape[0]))
    return resized.flatten()

def group_similar_images_v2(frames_dir):
    image_paths = os.listdir(frames_dir)
    image_paths.sort()  # Ensure the images are in chronological order
    images = [cv2.imread(os.path.join(frames_dir, image_path)) for image_path in image_paths]
    hashes = [tuple(calculate_hash_vertical(image)) for image in images]

    # Initialize the groups dictionary with the first image
    groups = {hashes[0]: [image_paths[0]]}

    for i in range(1, len(hashes)):
        hash_i = hashes[i]
        added_to_group = False

        for hash_g, group in groups.items():
            # Calculate the difference between the new hash and the hash in the group
            if len(hash_i) != len(hash_g):
                continue
            hash_diff = np.array(hash_i) ^ np.array(hash_g)
            if np.count_nonzero(hash_diff) <= 20:
                group.append(image_paths[i])
                added_to_group = True
                break

        # If the new image was not added to any group, start a new group
        if not added_to_group:
            groups[hash_i] = [image_paths[i]]

    return list(groups.values())

def create_master_image(frames_dir, image_group):
    image = cv2.imread(os.path.join(frames_dir, image_group[0]))
    for i in range(1, len(image_group)):
        image2 = cv2.imread(os.path.join(frames_dir, image_group[i]))
        image = cv2.bitwise_and(image, image2)
    return image

def create_master_image_v2(frames_dir, image_group):
    ''' Arranges the images in the group in descending order of name and returns the first image in the list '''
    image_group.sort(reverse=True)
    return cv2.imread(os.path.join(frames_dir, image_group[0]))

def process_image(image_path, frames_dir, redacted_frames_dir, use_face_detection=False, master_image_cv=None):
    profiler = cProfile.Profile()
    profiler.enable()

    if master_image_cv is None:
        img = Image.open(os.path.join(frames_dir, image_path))
    else:
        img = Image.fromarray(cv2.cvtColor(master_image_cv, cv2.COLOR_BGR2RGB))
    if use_face_detection:
        # img = Image.fromarray(mask_partial_faces(np.array(img)))
        mask = mask_partial_faces(np.array(img))
        img = Image.fromarray(cv2.bitwise_and(np.array(img), mask))

    # Pass the image to the redactor
    redacted_image = engine.redact(img, fill=(255, 192, 203), 
                                    # ocr_kwargs={"config": custom_config, "lang": "eng", "timeout": 60},
                                    ad_hoc_recognizers=[
                                        address_recognizer_v2, number_recognizer, pan_recognizer, id_recognizer, alphanum_recognizer
                                        ])
    redacted_image.save(os.path.join(redacted_frames_dir, image_path), quality=50, optimize=True)

    profiler.disable()
    profiler.dump_stats('process_image.prof')

def CLAHE(img, clipLimit=5, tileGridSize=(9,9)):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    img = clahe.apply(img)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def process_image_v2(img, use_face_detection=False):
    """ 
    Inputs: master image (cv2 image), use_face_detection (bool)
    Return: text bboxes and face mask 
    """
    profiler = cProfile.Profile()
    profiler.enable()

    mask = mask_partial_faces(img) if use_face_detection else None
    # Preprocess the image
    img = CLAHE(img, clipLimit=10, tileGridSize=(20,20))

    # Get the OCR confidence scores of the text in the img
    # ocr_res = pytesseract.image_to_data(img, output_type=Output.DICT, config=custom_config, lang="eng", timeout=60)
    # confidences = set(ocr_res['conf']) - set([-1])
    # if any(conf < 75 for conf in confidences):
    #     profiler.disable()
    #     profiler.dump_stats('process_image_v2.prof')
    #     return [], mask
    
    # Pass the image to the analyzer (an_engine)
    bboxes = an_engine.analyze(Image.fromarray(img),
                               ocr_kwargs={"config": custom_config, "lang": "eng", "timeout": 5},
                               ad_hoc_recognizers=[address_recognizer_v2, number_recognizer, pan_recognizer, id_recognizer, alphanum_recognizer])
    
    profiler.disable()
    profiler.dump_stats('process_image_v2.prof')
    return bboxes, mask


def redact_ThreadPool(frames_dir, redacted_frames_dir, use_face_detection):
    profiler = cProfile.Profile()
    profiler.enable()
    with concurrent.futures.ThreadPoolExecutor() as executor:
        image_paths = os.listdir(frames_dir)
        futures = [executor.submit(process_image, image_path, frames_dir, redacted_frames_dir, use_face_detection) for image_path in image_paths]
        concurrent.futures.wait(futures)
    profiler.disable()
    profiler.dump_stats('redact_ThreadPool.prof')
    return 'Success'

async def redact_ThreadPool_v2(frames_dir, redacted_frames_dir, use_face_detection):
    profiler = cProfile.Profile()
    profiler.enable()
    with concurrent.futures.ThreadPoolExecutor() as executor:
        loop = asyncio.get_event_loop()
        image_paths = os.listdir(frames_dir)
        tasks = [loop.run_in_executor(executor, process_image, image_path, frames_dir, redacted_frames_dir, use_face_detection) for image_path in image_paths]
        await asyncio.gather(*tasks)
    profiler.disable()
    profiler.dump_stats('redact_ThreadPool_v2.prof')
    return 'Success'

async def redact_ThreadPool_v3(frames_dir, redacted_frames_dir, use_face_detection):
    profiler = cProfile.Profile()
    profiler.enable()

    with concurrent.futures.ThreadPoolExecutor() as executor:
        loop = asyncio.get_event_loop()
        image_groups = group_similar_images_v2(frames_dir)
        print(f"Total number of images: {len(os.listdir(frames_dir))}")
        print(f"Number of groups: {len(image_groups)}")

        master_images = [create_master_image_v2(frames_dir, image_group) for image_group in image_groups]
        tasks = [loop.run_in_executor(executor, process_image_v2, master_image, use_face_detection) for master_image in master_images]
        results = await asyncio.gather(*tasks)

    for i, image_group in enumerate(image_groups):
        bboxes, face_mask = results[i]
        # Apply the mask to all the images in the group; Redact the bboxes for all the images in the group
        for image_path in image_group:
            image = cv2.imread(os.path.join(frames_dir, image_path))
            image = cv2.bitwise_and(image, face_mask) if use_face_detection else image
            final_image = image.copy()
            for bbox in bboxes:
                x0, y0, x1, y1 = bbox.left, bbox.top, bbox.left + bbox.width, bbox.top + bbox.height
                # cv2.rectangle(final_image, (x0, y0), (x1, y1), (255, 192, 203), -1)
                cv2.rectangle(final_image, (x0, y0), (x1, y1), (203, 192, 255), -1)
            
            cv2.imwrite(os.path.join(redacted_frames_dir, image_path), final_image, [cv2.IMWRITE_JPEG_QUALITY, 50, cv2.IMWRITE_JPEG_OPTIMIZE, 1])

    profiler.disable()
    profiler.dump_stats('redact_ThreadPool_v3.prof')
    return 'Success'

async def redact_worker_pool(frames_dir, redacted_frames_dir, use_face_detection, worker_pool):
    loop = asyncio.get_event_loop()
    image_groups = group_similar_images_v2(frames_dir)
    print(f"Total number of images: {len(os.listdir(frames_dir))}")
    print(f"Number of groups: {len(image_groups)}")

    master_images = [create_master_image_v2(frames_dir, image_group) for image_group in image_groups]
    tasks = [(master_image, use_face_detection) for master_image in master_images]
    results = await loop.run_in_executor(None, worker_pool.starmap, process_image_v2, tasks)

    for i, image_group in enumerate(image_groups):
        bboxes, face_mask = results[i]
        # Apply the mask to all the images in the group; Redact the bboxes for all the images in the group
        for image_path in image_group:
            image = cv2.imread(os.path.join(frames_dir, image_path))
            image = cv2.bitwise_and(image, face_mask) if use_face_detection else image
            final_image = image.copy()
            for bbox in bboxes:
                x0, y0, x1, y1 = bbox.left, bbox.top, bbox.left + bbox.width, bbox.top + bbox.height
                # cv2.rectangle(final_image, (x0, y0), (x1, y1), (255, 192, 203), -1)
                cv2.rectangle(final_image, (x0, y0), (x1, y1), (203, 192, 255), -1)
            
            cv2.imwrite(os.path.join(redacted_frames_dir, image_path), final_image, [cv2.IMWRITE_JPEG_QUALITY, 50, cv2.IMWRITE_JPEG_OPTIMIZE, 1])

    return 'Success'


async def redact_process_pool(frames_dir, redacted_frames_dir, use_face_detection, executor):
    profiler = cProfile.Profile()
    profiler.enable()

    image_groups = group_similar_images_v2(frames_dir)
    print(f"Total number of images: {len(os.listdir(frames_dir))}")
    print(f"Number of groups: {len(image_groups)}")
    master_images = [create_master_image_v2(frames_dir, image_group) for image_group in image_groups]

    loop = asyncio.get_running_loop()
    tasks = [loop.run_in_executor(executor, process_image_v2, master_image, use_face_detection) for master_image in master_images]
    results = await asyncio.gather(*tasks)

    for i, image_group in enumerate(image_groups):
        bboxes, face_mask = results[i]
        # Apply the mask to all the images in the group; Redact the bboxes for all the images in the group
        for image_path in image_group:
            image = cv2.imread(os.path.join(frames_dir, image_path))
            image = cv2.bitwise_and(image, face_mask) if use_face_detection else image
            final_image = image.copy()

            # if bboxes = [], blur the whole image
            # if len(bboxes) == 0:
            #     final_image = cv2.blur(final_image, (25, 25))
            #     cv2.imwrite(os.path.join(redacted_frames_dir, image_path), final_image, [cv2.IMWRITE_JPEG_QUALITY, 50, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
            #     continue

            for bbox in bboxes:
                x0, y0, x1, y1 = bbox.left, bbox.top, bbox.left + bbox.width, bbox.top + bbox.height
                # cv2.rectangle(final_image, (x0, y0), (x1, y1), (255, 192, 203), -1)
                cv2.rectangle(final_image, (x0, y0), (x1, y1), (203, 192, 255), -1)
            
            cv2.imwrite(os.path.join(redacted_frames_dir, image_path), final_image, [cv2.IMWRITE_JPEG_QUALITY, 50, cv2.IMWRITE_JPEG_OPTIMIZE, 1])

    profiler.disable()
    profiler.dump_stats('redact_process_pool.prof')
    return 'Success'