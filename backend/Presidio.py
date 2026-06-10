import asyncio
import os

import cv2
import numpy as np
from PIL import Image

from initialize_model import (
    an_engine,
    custom_config,
    address_recognizer_v2,
    number_recognizer,
    pan_recognizer,
    id_recognizer,
    alphanum_recognizer,
)


def calculate_hash_vertical(image, hash_size=64):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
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

def create_master_image_v2(frames_dir, image_group):
    ''' Arranges the images in the group in descending order of name and returns the first image in the list '''
    image_group.sort(reverse=True)
    return cv2.imread(os.path.join(frames_dir, image_group[0]))

def CLAHE(img, clipLimit=5, tileGridSize=(9,9)):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    img = clahe.apply(img)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def process_image_v2(img):
    """
    Input: master image (cv2 BGR image)
    Returns: text PII bounding boxes detected by Presidio
    """
    # Preprocess the image to improve OCR accuracy on low-contrast text
    img = CLAHE(img, clipLimit=10, tileGridSize=(20, 20))

    # Pass the image to the analyzer (an_engine)
    bboxes = an_engine.analyze(
        Image.fromarray(img),
        ocr_kwargs={"config": custom_config, "lang": "eng", "timeout": 5},
        ad_hoc_recognizers=[address_recognizer_v2, number_recognizer, pan_recognizer, id_recognizer, alphanum_recognizer],
    )
    return bboxes


async def redact_process_pool(frames_dir, redacted_frames_dir, executor):
    image_groups = group_similar_images_v2(frames_dir)
    print(f"Total number of images: {len(os.listdir(frames_dir))}")
    print(f"Number of groups: {len(image_groups)}")
    master_images = [create_master_image_v2(frames_dir, image_group) for image_group in image_groups]

    loop = asyncio.get_running_loop()
    tasks = [loop.run_in_executor(executor, process_image_v2, master_image) for master_image in master_images]
    results = await asyncio.gather(*tasks)

    for i, image_group in enumerate(image_groups):
        bboxes = results[i]
        # Redact the detected bounding boxes for all the images in the group
        for image_path in image_group:
            image = cv2.imread(os.path.join(frames_dir, image_path))
            final_image = image.copy()
            for bbox in bboxes:
                x0, y0, x1, y1 = bbox.left, bbox.top, bbox.left + bbox.width, bbox.top + bbox.height
                cv2.rectangle(final_image, (x0, y0), (x1, y1), (203, 192, 255), -1)

            cv2.imwrite(os.path.join(redacted_frames_dir, image_path), final_image, [cv2.IMWRITE_JPEG_QUALITY, 50, cv2.IMWRITE_JPEG_OPTIMIZE, 1])

    return 'Success'
