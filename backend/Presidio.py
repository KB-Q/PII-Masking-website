import asyncio
import logging
import os

import cv2
import numpy as np
from PIL import Image

from initialize_model import an_engine, custom_config, get_ad_hoc_recognizers

logger = logging.getLogger(__name__)

# Supported redaction styles
REDACT_BLACK = "black"
REDACT_BLUR = "blur"
REDACT_PIXELATE = "pixelate"
DEFAULT_STYLE = "black"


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

def process_image_v2(img, region=None):
    """
    Input: master image (cv2 BGR image), optional region preset name.
    Returns: text PII bounding boxes detected by Presidio.
    """
    # Preprocess the image to improve OCR accuracy on low-contrast text
    img = CLAHE(img, clipLimit=10, tileGridSize=(20, 20))

    # Pass the image to the analyzer (an_engine). Built-in recognizers
    # (PERSON, EMAIL, PHONE, CREDIT_CARD, ...) always run; the region preset
    # adds extra ad-hoc recognizers on top.
    bboxes = an_engine.analyze(
        Image.fromarray(img),
        ocr_kwargs={"config": custom_config, "lang": "eng", "timeout": 5},
        ad_hoc_recognizers=get_ad_hoc_recognizers(region),
    )
    return bboxes


def apply_redaction(image, bboxes, style=DEFAULT_STYLE):
    """Redact each bounding box on a BGR image using the chosen style.

    Styles:
      black    - fill with an opaque black rectangle (default; most private)
      blur     - heavy Gaussian blur of the region
      pixelate - mosaic / pixelation of the region
    """
    out = image.copy()
    h, w = out.shape[:2]
    for bbox in bboxes:
        # Clamp coordinates to image bounds
        x0 = max(0, bbox.left)
        y0 = max(0, bbox.top)
        x1 = min(w, bbox.left + bbox.width)
        y1 = min(h, bbox.top + bbox.height)
        if x1 <= x0 or y1 <= y0:
            continue

        if style == REDACT_BLUR:
            roi = out[y0:y1, x0:x1]
            # Kernel scales with region size; must be odd
            k = max(15, (min(x1 - x0, y1 - y0) // 2) * 2 + 1)
            out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
        elif style == REDACT_PIXELATE:
            roi = out[y0:y1, x0:x1]
            small = cv2.resize(roi, (max(1, (x1 - x0) // 10), max(1, (y1 - y0) // 10)),
                               interpolation=cv2.INTER_LINEAR)
            out[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        else:  # REDACT_BLACK
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 0, 0), -1)
    return out


def _write_image(path, image):
    """Write a redacted image, preserving near-original quality.

    PNGs stay lossless; JPEGs are written at high quality (95) instead of the
    old quality-50 that mangled consumer images.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".png":
        cv2.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    else:
        cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_OPTIMIZE, 1])


async def redact_process_pool(frames_dir, redacted_frames_dir, executor, region=None, style=DEFAULT_STYLE):
    image_groups = group_similar_images_v2(frames_dir)
    logger.info("Total images: %d, similar-frame groups: %d",
                len(os.listdir(frames_dir)), len(image_groups))
    master_images = [create_master_image_v2(frames_dir, image_group) for image_group in image_groups]

    loop = asyncio.get_running_loop()
    tasks = [loop.run_in_executor(executor, process_image_v2, master_image, region) for master_image in master_images]
    results = await asyncio.gather(*tasks)

    for i, image_group in enumerate(image_groups):
        bboxes = results[i]
        # Apply the master frame's detections to every image in the group
        for image_path in image_group:
            image = cv2.imread(os.path.join(frames_dir, image_path))
            final_image = apply_redaction(image, bboxes, style)
            _write_image(os.path.join(redacted_frames_dir, image_path), final_image)

    return 'Success'
