"""Ink-support check (hard rule of experiment E): a restored image may only be used if every wall
found on it has ink support in the ORIGINAL. For each wall segment found on the restored image:
the fraction of its centreline (and of its thick band, +- half thickness) whose pixels, dilated by
``tol_px``, are ink in the original cleaned page."""

from __future__ import annotations

import cv2
import numpy as np


def ink_support(walls, orig_ink: np.ndarray, tol_px: int = 3, wall_thr: float = 0.5) -> dict:
    h, w = orig_ink.shape
    k = 2 * tol_px + 1
    dil = cv2.dilate(orig_ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    per, tot_len, sup_len, band_sup = [], 0.0, 0.0, 0.0
    for wl in walls:
        p0, p1 = np.array(wl.p0, float), np.array(wl.p1, float)
        L = float(np.linalg.norm(p1 - p0))
        if L < 1:
            continue
        n = max(int(L), 2)
        pts = np.linspace(p0, p1, n)
        xs = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
        c = float(dil[ys, xs].mean())
        # band: any ink within +- half thickness across the wall (covers outline/hatched walls)
        m = np.zeros((h, w), np.uint8)
        cv2.line(m, tuple(np.rint(p0).astype(int)), tuple(np.rint(p1).astype(int)), 1,
                 max(int(round(wl.thickness_px)), 1))
        band = float(dil[m > 0].mean()) if m.any() else 0.0
        per.append({"id": wl.id, "len_px": round(L, 1), "center": round(c, 3), "band": round(band, 3)})
        tot_len += L
        sup_len += L * c
        band_sup += L * band
    flagged = [p for p in per if p["center"] < wall_thr]
    return {
        "n_walls": len(per),
        "support_center": round(sup_len / tot_len, 3) if tot_len else None,
        "support_band": round(band_sup / tot_len, 3) if tot_len else None,
        "n_flagged": len(flagged),
        "flagged_len_share": round(sum(p["len_px"] for p in flagged) / tot_len, 3) if tot_len else None,
        "flagged": flagged[:20],
        "tol_px": tol_px,
        "wall_thr": wall_thr,
    }
