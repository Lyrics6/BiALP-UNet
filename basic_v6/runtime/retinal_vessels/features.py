"""Multi-scale image features; no annotations are consulted in this module."""
from __future__ import annotations

from functools import lru_cache
import cv2
import numpy as np
from scipy import ndimage as ndi

cv2.setNumThreads(1)

FEATURE_VERSION = "green_hessian_line_v1"
WORKING_MAX_SIDE = 640


def estimate_fov(rgb: np.ndarray) -> np.ndarray:
    """Largest non-black region, hole filling, then a small border erosion."""
    mask = rgb.max(axis=2) > 15
    labels, count = ndi.label(mask)
    if not count:
        raise ValueError("No retinal field of view found (image may be all black)")
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    mask = labels == sizes.argmax()
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_closing(mask, iterations=3)
    return ndi.binary_erosion(mask, iterations=2)


def resize_for_features(rgb: np.ndarray, fov: np.ndarray, max_side: int = WORKING_MAX_SIDE):
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale == 1:
        return rgb, fov
    shape = (max(1, round(w * scale)), max(1, round(h * scale)))
    return (cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA),
            cv2.resize(fov.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST).astype(bool))


def _robust_scale(image: np.ndarray, fov: np.ndarray, low=1, high=99) -> np.ndarray:
    a, b = np.percentile(image[fov], [low, high])
    return np.clip((image - a) / max(float(b - a), 1e-6), 0, 1).astype(np.float32)


@lru_cache(maxsize=32)
def _line_kernels(length: int) -> tuple[np.ndarray, ...]:
    result = []
    radius = length // 2
    for angle in np.linspace(0, np.pi, 12, endpoint=False):
        kernel = np.zeros((length, length), np.float32)
        dx, dy = radius * np.cos(angle), radius * np.sin(angle)
        cv2.line(kernel, (round(radius - dx), round(radius - dy)),
                 (round(radius + dx), round(radius + dy)), 1.0, 1, cv2.LINE_8)
        kernel /= kernel.sum()
        result.append(kernel)
    return tuple(result)


def extract_features(rgb: np.ndarray, fov: np.ndarray) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return HxWxF float32 features, names, and an untrained line-filter score."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected uint8 RGB image")
    if fov.shape != rgb.shape[:2] or np.count_nonzero(fov) < 100:
        raise ValueError("FOV must match the image and contain at least 100 pixels")
    g = _robust_scale(rgb[:, :, 1].astype(np.float32), fov)
    # Padding from the nearest interior pixel prevents black-image borders creating ridges.
    _, nearest = ndi.distance_transform_edt(~fov, return_indices=True)
    g[~fov] = g[tuple(nearest[:, ~fov])]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(np.round(g * 255).astype(np.uint8)).astype(np.float32) / 255
    inv = 1 - enhanced
    arrays = [g, enhanced]
    names = ["green", "green_clahe"]
    for sigma in [8, 16]:
        arrays.append(ndi.gaussian_filter(enhanced, sigma) - enhanced)
        names.append(f"dark_background_sigma{sigma}")
    for sigma in [0.8, 1.3, 2.0, 3.2]:
        xx = ndi.gaussian_filter(inv, sigma, order=(0, 2)) * sigma ** 2
        yy = ndi.gaussian_filter(inv, sigma, order=(2, 0)) * sigma ** 2
        xy = ndi.gaussian_filter(inv, sigma, order=(1, 1)) * sigma ** 2
        delta = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
        ea, eb = (xx + yy - delta) / 2, (xx + yy + delta) / 2
        choose = np.abs(ea) <= np.abs(eb)
        small, large = np.where(choose, ea, eb), np.where(choose, eb, ea)
        ratio = small / (large + 1e-8)
        energy = small ** 2 + large ** 2
        vesselness = np.exp(-(ratio ** 2) / 0.5) * (1 - np.exp(-energy / (2 * 0.025 ** 2)))
        vesselness[large >= 0] = 0
        arrays.extend([small, large, vesselness])
        names.extend([f"hessian_small_{sigma}", f"hessian_large_{sigma}", f"vesselness_{sigma}"])
    line_scores = []
    for length in [5, 9, 15, 21]:
        responses = np.stack([cv2.filter2D(inv, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
                              for k in _line_kernels(length)], axis=2)
        mean = cv2.blur(inv, (length, length))
        response = responses.max(axis=2) - mean
        arrays.extend([response, responses.std(axis=2)])
        names.extend([f"line_max_{length}", f"line_std_{length}"])
        line_scores.append(response)
    for length in [5, 11, 21]:
        mean = cv2.blur(enhanced, (length, length))
        var = np.maximum(cv2.blur(enhanced ** 2, (length, length)) - mean ** 2, 0)
        arrays.extend([mean - enhanced, np.sqrt(var)])
        names.extend([f"local_contrast_{length}", f"local_std_{length}"])
    features = np.stack(arrays, axis=2).astype(np.float32)
    score = _robust_scale(np.mean(line_scores, axis=0), fov, low=5, high=99.5)
    score[~fov] = 0
    return features, names, score

