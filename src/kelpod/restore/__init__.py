"""Experiment E step 0: restoration of the cleaned page BEFORE segmentation (default off).

The restored image replaces only the page the segmenter sees; OCR, geometry and dimensions use the
original cleaned page. Every wall found on the restored image is checked for ink support in the
original (:func:`ink_support`). Enabled by ``kelpod.pipeline.convert(restore=...)`` or env
``KELPOD_RESTORE`` (a classical method name) / ``KELPOD_RESTORE_IMAGE`` (path of a precomputed
restored gray image with the shape of the cleaned page, e.g. from a GPU job).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from kelpod.restore.classical import CLASSICAL
from kelpod.restore.support import ink_support

LAST: dict = {}
"""Support report of the last restored conversion in this process (for experiment scripts)."""


def restored_page(page, restore: str | Path):
    """Return a copy of ``page`` whose image/ink come from the restored gray image."""
    from kelpod.clean import clean_image

    if isinstance(restore, str) and restore in CLASSICAL:
        gray = CLASSICAL[restore](page.image)
    else:
        gray = cv2.imread(str(restore), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != page.image.shape:
            raise ValueError(f"restored image {restore} missing or shape != page {page.image.shape}")
    res = clean_image(gray, page.dpi, deskew=False)  # already deskewed with the original
    return page.model_copy(update={"image": res.image, "ink": res.ink})


__all__ = ["CLASSICAL", "LAST", "ink_support", "restored_page"]
