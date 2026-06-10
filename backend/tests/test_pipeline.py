"""Tests for the redaction pipeline (detection, styles, region presets)."""
import cv2
import numpy as np

from Presidio import (
    process_image_v2,
    apply_redaction,
    REDACT_BLACK,
    REDACT_BLUR,
    REDACT_PIXELATE,
)
from initialize_model import get_ad_hoc_recognizers


def test_detects_pii_on_sample(sample_image_path):
    """The pipeline should find text PII on a real KYC screenshot."""
    img = cv2.imread(sample_image_path)
    bboxes = process_image_v2(img, region="india_kyc")
    assert len(bboxes) > 0
    # bounding boxes expose left/top/width/height
    b = bboxes[0]
    assert all(hasattr(b, attr) for attr in ("left", "top", "width", "height"))


def test_region_presets_differ(sample_image_path):
    """india_kyc is more aggressive than the generic built-ins-only preset."""
    img = cv2.imread(sample_image_path)
    generic = process_image_v2(img, region="generic")
    kyc = process_image_v2(img, region="india_kyc")
    assert len(kyc) >= len(generic)


def test_get_ad_hoc_recognizers():
    assert get_ad_hoc_recognizers("generic") == []
    assert len(get_ad_hoc_recognizers("india_kyc")) == 5
    # unknown region falls back to generic (empty)
    assert get_ad_hoc_recognizers("atlantis") == []


def test_apply_redaction_black_changes_boxes(sample_image_path):
    """Black redaction should zero out pixels inside detected boxes."""
    img = cv2.imread(sample_image_path)
    bboxes = process_image_v2(img, region="india_kyc")
    out = apply_redaction(img, bboxes, REDACT_BLACK)
    assert out.shape == img.shape
    # at least one box region should now be black
    b = bboxes[0]
    region = out[b.top:b.top + b.height, b.left:b.left + b.width]
    assert region.size == 0 or region.sum() < img[b.top:b.top + b.height, b.left:b.left + b.width].sum()


def test_all_styles_preserve_shape(sample_image_path):
    img = cv2.imread(sample_image_path)
    bboxes = process_image_v2(img, region="india_kyc")
    for style in (REDACT_BLACK, REDACT_BLUR, REDACT_PIXELATE):
        out = apply_redaction(img, bboxes, style)
        assert out.shape == img.shape
        assert out.dtype == img.dtype


def test_redaction_handles_out_of_bounds_boxes():
    """Boxes partially/fully outside the image must not crash."""
    img = np.zeros((50, 50, 3), dtype=np.uint8)

    class Box:
        def __init__(self, left, top, width, height):
            self.left, self.top, self.width, self.height = left, top, width, height

    boxes = [Box(40, 40, 100, 100), Box(-10, -10, 5, 5), Box(0, 0, 50, 50)]
    out = apply_redaction(img, boxes, REDACT_BLACK)
    assert out.shape == img.shape
