"""Fill predicted vessel regions using neighboring color; never use vessel labels."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def fill_vessels(rgb: np.ndarray, vessel_mask: np.ndarray, fov_mask: np.ndarray,
                 dilation_radius: int = 1, method: str = "telea", radius: float = 3.0) -> dict:
    if method not in {"telea", "ns"}:
        raise ValueError("fill method must be telea or ns")
    if rgb.dtype != np.uint8 or rgb.shape[:2] != vessel_mask.shape or vessel_mask.shape != fov_mask.shape:
        raise ValueError("RGB image and masks must have matching shapes")
    if dilation_radius < 0 or radius <= 0:
        raise ValueError("Dilation radius must be non-negative and inpainting radius positive")
    fov = np.asarray(fov_mask, dtype=bool)
    repair_mask = np.asarray(vessel_mask, dtype=bool) & fov
    if dilation_radius:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation_radius + 1,) * 2)
        repair_mask = cv2.dilate(repair_mask.astype(np.uint8), k).astype(bool) & fov
    out = rgb.copy()
    if repair_mask.any():
        known = fov & ~repair_mask
        if not known.any():
            raise ValueError("No known retinal background remains for inpainting")
        # Extend known retinal colors outside the FOV to avoid black bleeding into edge vessels.
        _, indices = ndi.distance_transform_edt(~known, return_indices=True)
        padded = rgb.copy()
        outside = ~fov
        padded[outside] = rgb[tuple(indices[:, outside])]
        flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
        filled = cv2.inpaint(padded, repair_mask.astype(np.uint8) * 255, float(radius), flag)
        out[repair_mask] = filled[repair_mask]
    # This construction guarantees exact byte equality outside the repair mask.
    return {"filled_rgb": out, "repair_mask": repair_mask,
            "changed_fraction_in_fov": float(np.any(out != rgb, axis=2)[fov].mean()),
            "outside_repair_max_abs_change": int(np.max(np.abs(out[~repair_mask].astype(int) - rgb[~repair_mask].astype(int))))
            if (~repair_mask).any() else 0}

