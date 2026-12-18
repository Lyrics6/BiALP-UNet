"""Reproducible image-level training/validation and held-out evaluation."""
from __future__ import annotations

import csv
import importlib.metadata
import platform
from pathlib import Path
import time

import cv2
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .data import Record
from .features import FEATURE_VERSION, WORKING_MAX_SIDE, estimate_fov, extract_features, resize_for_features
from .io_utils import read_mask, read_rgb, write_json
from .metrics import binary_metrics, summarize_rows
from .repair import fill_vessels
from .segmentation import VesselSegmenter, clean_mask
from .visuals import save_outputs

SEED = 20261204
MIN_COMPONENT_AREA = 6


def environment_versions() -> dict:
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ["numpy", "scipy", "scikit-learn", "opencv-python-headless", "Pillow", "joblib"]:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "unknown"
    return result


def load_record(record: Record):
    rgb = read_rgb(record.image)
    truth = read_mask(record.label)
    fov = read_mask(record.fov) if record.fov else estimate_fov(rgb)
    if rgb.shape[:2] != truth.shape or truth.shape != fov.shape:
        raise ValueError(f"Image/label/FOV size mismatch: {record.image_id}")
    return rgb, truth, fov


def train_model(records: list[Record], output: str | Path, n_jobs: int = 4) -> dict:
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    training = [r for r in records if r.split == "train"]
    validation = [r for r in records if r.split == "validation"]
    if len(training) != 16 or len(validation) != 4:
        raise ValueError("This experiment requires 16 training and 4 validation DRIVE images")
    rng = np.random.default_rng(SEED)
    xs, ys = [], []
    start = time.perf_counter()
    feature_names = None
    for record in training:
        rgb, truth, fov = load_record(record)
        small, sfov = resize_for_features(rgb, fov)
        truth = cv2.resize(truth.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        feat, feature_names, _ = extract_features(small, sfov)
        chosen = []
        for cls, limit in [(True, 6000), (False, 12000)]:
            indices = np.flatnonzero(sfov & (truth == cls))
            chosen.append(rng.choice(indices, size=min(limit, len(indices)), replace=False))
        indices = np.concatenate(chosen)
        xs.append(feat.reshape(-1, feat.shape[2])[indices])
        ys.append(truth.ravel()[indices].astype(np.uint8))
        print(f"features {record.image_id}: sampled {len(indices)} pixels", flush=True)
    x, y = np.concatenate(xs), np.concatenate(ys)
    estimator = ExtraTreesClassifier(n_estimators=80, max_depth=18, min_samples_leaf=5,
                                    max_features=0.6, random_state=SEED, n_jobs=n_jobs)
    estimator.fit(x, y)
    print(f"model fit: {len(x)} sampled pixels, {x.shape[1]} features", flush=True)
    val_predictions = []
    for record in validation:
        rgb, truth, fov = load_record(record)
        feat, names, baseline = extract_features(rgb, fov)
        score = np.zeros(truth.shape, np.float32)
        score[fov] = estimator.predict_proba(np.ascontiguousarray(feat[fov]))[:, 1]
        val_predictions.append((record.image_id, truth, fov, score, baseline))
        print(f"validation response {record.image_id}", flush=True)
    grid = []
    for threshold in np.round(np.arange(0.10, 0.801, 0.02), 2):
        for method, position in [("ensemble", 3), ("line", 4)]:
            values = [binary_metrics(v[1], clean_mask(v[position], v[2], float(threshold), MIN_COMPONENT_AREA), v[2])["dice"]
                      for v in val_predictions]
            grid.append({"method": method, "threshold": float(threshold), "validation_macro_dice": float(np.mean(values))})
    best = {method: max([g for g in grid if g["method"] == method],
                        key=lambda r: (r["validation_macro_dice"], r["threshold"])) for method in ["ensemble", "line"]}
    bundle = {"estimator": estimator, "feature_version": FEATURE_VERSION, "feature_names": feature_names,
              "threshold": best["ensemble"]["threshold"], "baseline_threshold": best["line"]["threshold"],
              "min_component_area": MIN_COMPONENT_AREA, "working_max_side": WORKING_MAX_SIDE,
              "seed": SEED, "environment": environment_versions(),
              "train_image_ids": [r.image_id for r in training],
              "validation_image_ids": [r.image_id for r in validation]}
    model_path = output / "vessel_ensemble.joblib"
    joblib.dump(bundle, model_path, compress=3)
    importances = sorted(zip(feature_names, estimator.feature_importances_.tolist()), key=lambda pair: pair[1], reverse=True)
    summary = {k: v for k, v in bundle.items() if k != "estimator"}
    summary.update({"sampled_training_pixels": len(x), "training_seconds": time.perf_counter() - start,
                    "threshold_selection": "Highest image-macro Dice on 4 validation images; no test images used",
                    "best_validation": best, "feature_importance": [{"feature": n, "importance": v} for n, v in importances]})
    write_json(output / "training_summary.json", summary)
    write_csv(output / "threshold_search.csv", grid)
    print(f"saved model: {model_path}; thresholds: {best}", flush=True)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def evaluate(records: list[Record], model_path: str | Path, output: str | Path,
             save_all: bool = True, n_jobs: int = 4, limit: int | None = None) -> dict:
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    segmenter = VesselSegmenter(model_path, n_jobs)
    rows = []; audits = []
    chosen = records[:limit] if limit else records
    for record in chosen:
        start = time.perf_counter()
        rgb, truth, fov = load_record(record)
        result = segmenter.predict(rgb, fov)
        elapsed = time.perf_counter() - start
        for method, mask_key, score_key in [("ensemble", "vessel_mask", "score"), ("line", "baseline_mask", "baseline_score")]:
            scores = binary_metrics(truth, result[mask_key], fov, result[score_key])
            rows.append({"dataset": record.dataset, "image_id": record.image_id, "split": record.split,
                         "method": method, **scores, "segmentation_seconds": elapsed})
        if save_all or len(audits) < 3:
            repair = fill_vessels(rgb, result["vessel_mask"], fov)
            scores = next(r for r in reversed(rows) if r["method"] == "ensemble")
            save_outputs(output / "images", record.image_id, rgb, result, repair, truth, scores)
            audits.append({"image_id": record.image_id,
                           "outside_repair_max_abs_change": repair["outside_repair_max_abs_change"],
                           "changed_fraction_in_fov": repair["changed_fraction_in_fov"],
                           "repair_fraction_in_fov": float(repair["repair_mask"][fov].mean())})
        print(f"{record.dataset} {record.image_id}: Dice={rows[-2]['dice']:.4f}, recall={rows[-2]['recall']:.4f}, {elapsed:.2f}s", flush=True)
    summary = {"dataset": chosen[0].dataset if chosen else "unknown", "images": len(chosen),
               "evaluation_fov": "Provided official FOV" if all(r.fov for r in chosen) else "Estimated FOV (largest non-black component, erosion=2)",
               "ground_truth": "First observer for DRIVE; Adam Hoover annotation for STARE; manual1 for HRF",
               "metric_definition": "Strict pixelwise inside FOV; macro is per-image mean; AP is sklearn average_precision_score",
               "threshold": segmenter.threshold, "baseline_threshold": segmenter.baseline_threshold,
               "methods": {method: summarize_rows([r for r in rows if r["method"] == method]) for method in ["ensemble", "line"]},
               "repair_audits": audits, "environment": environment_versions()}
    write_csv(output / "per_image_metrics.csv", rows)
    write_json(output / "summary.json", summary)
    return summary

