"""Classical (no network) restorers for line drawings, experiment E step 0. All: uint8 gray in,
uint8 gray out, same size, white paper = 255. These are the baselines a network must beat."""

from __future__ import annotations

import cv2
import numpy as np


def nlm_unsharp(gray: np.ndarray) -> np.ndarray:
    """Non-local-means denoise (h=8) then unsharp mask (radius ~1.5 px, amount 1.0)."""
    d = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=5, searchWindowSize=15)
    blur = cv2.GaussianBlur(d, (0, 0), 1.5)
    return cv2.addWeighted(d, 2.0, blur, -1.0, 0)


def adaptive_close(gray: np.ndarray) -> np.ndarray:
    """Median denoise, Gaussian adaptive threshold (block ~1.5 mm at 200 dpi relative to paper),
    3x3 morphological closing (bridges 1-px gaps in broken lines), then a small opening-free
    despeckle by connected components (< 6 px). Output is binary (0 / 255)."""
    g = cv2.medianBlur(gray, 3)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    small = np.isin(lab, np.nonzero(stats[:, cv2.CC_STAT_AREA] < 6)[0]) & (lab > 0)
    bw[small] = 0
    return (255 - bw).astype(np.uint8)


CLASSICAL = {"nlm_unsharp": nlm_unsharp, "adaptive_close": adaptive_close}
