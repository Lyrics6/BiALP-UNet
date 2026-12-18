"""Segmentation inference and a stable public interface for team integration."""
from __future__ import annotations

from pathlib import Path
import cv2
import joblib
import numpy as np
from scipy import ndimage as ndi

from .features import FEATURE_VERSION, estimate_fov, extract_features, resize_for_features


def clean_mask(score: np.ndarray, fov: np.ndarray, threshold: float, min_area: int = 6) -> np.ndarray:
    binary = (score >= threshold) & fov
    labels, count = ndi.label(binary, structure=np.ones((3, 3)))
    if count:
        sizes = np.bincount(labels.ravel())
        keep = sizes >= min_area; keep[0] = False
        binary = keep[labels]
    return binary


class VesselSegmenter:
    """Input is uint8 RGB. Outputs retain the input dimensions and coordinates."""

    def __init__(self, model_path: str | Path, n_jobs: int = 4):
        # Load only this project's supplied model or models you trained yourself.
        self.bundle = joblib.load(model_path)
        if self.bundle["feature_version"] != FEATURE_VERSION:
            raise ValueError("Model and feature code versions do not match")
        self.model = self.bundle["estimator"]
        self.model.n_jobs = n_jobs
        self.threshold = float(self.bundle["threshold"])
        self.baseline_threshold = float(self.bundle["baseline_threshold"])

    def predict(self, rgb: np.ndarray, fov_mask: np.ndarray | None = None,
                method: str = "ensemble", threshold: float | None = None) -> dict:
        if method not in {"ensemble", "line"}:
            raise ValueError("method must be ensemble or line")
        fov = estimate_fov(rgb) if fov_mask is None else np.asarray(fov_mask, dtype=bool)
        small, sfov = resize_for_features(rgb, fov, max_side=int(self.bundle.get("working_max_side", 640)))
        features, names, baseline = extract_features(small, sfov)
        if names != self.bundle["feature_names"]:
            raise ValueError("Feature order differs from the training model")
        score = np.zeros(sfov.shape, np.float32)
        if method == "line":
            score[:] = baseline
        else:
            x = np.ascontiguousarray(features[sfov])
            prediction = []
            for begin in range(0, len(x), 65536):
                prediction.append(self.model.predict_proba(x[begin:begin + 65536])[:, 1])
            score[sfov] = np.concatenate(prediction).astype(np.float32)
        selected_threshold = (self.threshold if method == "ensemble" else self.baseline_threshold) if threshold is None else threshold
        min_area = int(self.bundle["min_component_area"])
        mask = clean_mask(score, sfov, selected_threshold, min_area)
        line_mask = clean_mask(baseline, sfov, self.baseline_threshold, min_area)
        if score.shape != rgb.shape[:2]:
            shape = (rgb.shape[1], rgb.shape[0])
            score = cv2.resize(score, shape, interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST).astype(bool)
            baseline = cv2.resize(baseline, shape, interpolation=cv2.INTER_LINEAR)
            line_mask = cv2.resize(line_mask.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST).astype(bool)
        score[~fov] = 0; mask &= fov
        baseline[~fov] = 0; line_mask &= fov
        return {"score": score, "vessel_mask": mask, "fov_mask": fov,
                "baseline_score": baseline, "baseline_mask": line_mask,
                "threshold": float(selected_threshold), "method": method,
                "working_shape": list(sfov.shape)}

