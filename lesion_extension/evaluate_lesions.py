"""Fixed-model lesion localization on the historical 27-image benchmark.

Prediction uses image-only stages. Ground truth is read after prediction,
transformed by the already-frozen matrix, never used to set a threshold.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import json
import time

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score

from methods import ROOT, PROJECT, MODELS, Method, data, digest, module, read

OUTPUT = ROOT / "lesion_benchmark_round1"
MODEL = None
CALIBRATION = None
PREPROCESS = None
NAMES = ["normal_pca", "paper3", "paper4", "source_pca", "he", "source_he", "normal_pca96", "source_pca96", "source_he96", "spatial_pca", "spatial_he"]


def init(name):
    global MODEL, CALIBRATION, PREPROCESS
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=2)
    MODEL = Method(name)
    CALIBRATION = read(MODELS / name / "calibration.json")
    PREPROCESS = module("lesion_eval_frozen_warp", PROJECT / "basic_v6/preprocess.py")


def canvas(array, binary=False):
    if array.shape == (762, 1024):
        return array.copy()
    assert array.shape == (192, 192)
    result = np.zeros((762, 1024), bool if binary else np.float32)
    image = Image.fromarray(np.uint8(array) * 255 if binary else array.astype(np.float32))
    resized = np.asarray(image.resize((532, 529), Image.Resampling.NEAREST if binary else Image.Resampling.BILINEAR))
    result[119:648, 191:723] = resized > 0 if binary else resized
    return result


def prediction(record):
    result = MODEL.raw(record)
    arrays = data(record, ("normalized", "filled", "fov", "vessel_mask", "hemorrhage_score", "matrix"))
    valid, score = result["valid"], result["score"]
    common = (score > CALIBRATION["pixel_scale_q995"]) & valid
    name = MODEL.kind
    if name in {"spatial_pca", "spatial_he"}:
        threshold = read(MODELS / "spatial_pca/calibration.json")["pixel_scale_q995"]
        if name == "spatial_pca":
            spatial, spatial_valid = score, valid
        else:
            _, residual, spatial_valid = MODEL.model.reconstruct(arrays["filled"], arrays["fov"])
            spatial_valid &= MODEL.spatial_support
            spatial = np.maximum(0, (residual - MODEL.spatial_median) / MODEL.spatial_scale)
        candidates = (spatial > threshold) & spatial_valid
        # Match the PCA baseline's visual-boundary postprocessing, applying
        # it to the new spatially normalized candidates.
        from methods import normal_api
        native = normal_api.visual_boundaries(arrays["filled"], candidates, spatial_valid)
        if name == "spatial_he":
            from hemorrhage_v6 import clean_he
            native |= clean_he(arrays["hemorrhage_score"], arrays["fov"], .775)
    elif name == "normal_pca":
        native = MODEL.model.predict(arrays["filled"], arrays["fov"])["anomaly"]
    elif name in {"source_pca", "source_he"}:
        native = MODEL.model.predict(arrays["normalized"], arrays["fov"], arrays["vessel_mask"])["anomaly_mask"]
        if name == "source_he":
            from hemorrhage_v6 import clean_he
            native = native | clean_he(arrays["hemorrhage_score"], arrays["fov"], .775)
    elif name == "he":
        from hemorrhage_v6 import clean_he
        native = clean_he(score, arrays["fov"], .775)
    else:
        native = (score > CALIBRATION["native_pixel_candidate_threshold"]) & valid
    score_canvas = canvas(score)
    valid_canvas = canvas(valid, True) & arrays["fov"]
    score_canvas[~valid_canvas] = 0
    return dict(common=canvas(common, True) & arrays["fov"], native=canvas(native, True) & arrays["fov"],
                score=score_canvas, valid=valid_canvas, arrays=arrays, coverage=result["coverage"])


def ground_truth(record, matrix, fov):
    stem = Path(record["image_path"]).stem
    gt_root = PROJECT / "extension_restart_20261211/data_sources/A. Segmentation/2. All Segmentation Groundtruths/b. Testing Set"
    results = {}
    for code in ("MA", "HE", "EX", "SE"):
        paths = list(gt_root.rglob(stem + "_" + code + ".tif"))
        if not paths:
            continue
        assert len(paths) == 1
        # Original TIFF foreground may be palette index 1 or luminance 76.
        with Image.open(paths[0]) as image:
            binary = np.asarray(image.convert("L")) > 0
        warped = PREPROCESS.warp(Image.fromarray(np.uint8(binary) * 255), matrix, (1024, 762), True)
        results[code] = (np.asarray(warped) > 0) & fov
    if not results:
        raise ValueError("No available lesion annotations: " + stem)
    return results


def counts(pred, truth, fov):
    tp = int((pred & truth & fov).sum())
    fp = int((pred & ~truth & fov).sum())
    fn = int((~pred & truth & fov).sum())
    return dict(tp=tp, fp=fp, fn=fn, dice=float(2 * tp / max(1, 2 * tp + fp + fn)),
                recall=float(tp / max(1, tp + fn)), precision=float(tp / max(1, tp + fp)))


def one(record):
    start = time.monotonic()
    pred = prediction(record)
    arrays = pred["arrays"]
    # Annotation loading deliberately occurs after image-only inference.
    truths = ground_truth(record, arrays["matrix"], arrays["fov"])
    union = np.logical_or.reduce(list(truths.values()))
    row = dict(image_id=record["image_id"], method=MODEL.name, available_classes=";".join(truths),
               gt_pixels=int(union.sum()), analysis_coverage=pred["coverage"],
               gt_outside_analysis=int((union & ~pred["valid"]).sum()))
    for mode in ("common", "native"):
        row.update({mode + "_" + k: v for k, v in counts(pred[mode], union, arrays["fov"]).items()})
        for code, gt in truths.items():
            row[mode + "_" + code + "_recall"] = float((pred[mode] & gt).sum() / gt.sum()) if gt.any() else None
    row["pixel_ap"] = float(average_precision_score(union[arrays["fov"]], pred["score"][arrays["fov"]])) if union.any() else None
    row["seconds"] = round(time.monotonic() - start, 2)
    return row


def summarize(records):
    output = dict(n=len(records), mean_analysis_coverage=float(np.mean([r["analysis_coverage"] for r in records])),
                  mean_pixel_ap=float(np.mean([r["pixel_ap"] for r in records if r["pixel_ap"] is not None])),
                  gt_outside_analysis=sum(r["gt_outside_analysis"] for r in records),
                  total_gt_pixels=sum(r["gt_pixels"] for r in records))
    for mode in ("common", "native"):
        output[mode] = {"macro_" + metric: float(np.mean([r[mode + "_" + metric] for r in records]))
                        for metric in ("dice", "recall", "precision")}
        tp, fp, fn = [sum(r[mode + "_" + key] for r in records) for key in ("tp", "fp", "fn")]
        output[mode].update(tp=tp, fp=fp, fn=fn, micro_dice=float(2 * tp / max(1, 2 * tp + fp + fn)))
        for code in ("MA", "HE", "EX", "SE"):
            values = [r[mode + "_" + code + "_recall"] for r in records if r.get(mode + "_" + code + "_recall") is not None]
            output[mode][code + "_recall"] = float(np.mean(values)) if values else None
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    assert (ROOT / "selection_lock.json").exists()
    rows = [r for r in read(ROOT / "heldout_manifest_v2.json")["rows"] if r["role"] == "lesion_test"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = dict(scope="Historical IDRiD lesion benchmark; not a newly unseen full-system blind test",
                  protocol_sha256=digest(ROOT / "protocol_v2.json"),
                  gt_scope="Union of available MA/HE/EX/SE masks; missing class omitted from per-class recall",
                  evaluation_domain="Entire target FOV; lesions outside analysis ROI count as misses",
                  common_rule="Normal-calibration valid pixel q99.5 for every method",
                  native_rule="Each method's frozen postprocessing; V6 HE uses threshold .775",
                  image_fusions_have_no_pixel_prediction=True, methods={})
    for name in NAMES:
        path = OUTPUT / (name + ".json")
        if path.exists():
            records = read(path)
        else:
            records = []
            with ProcessPoolExecutor(max_workers=args.workers, initializer=init, initargs=(name,)) as pool:
                futures = [pool.submit(one, r) for r in rows]
                for future in as_completed(futures):
                    records.append(future.result())
                    if len(records) % 9 == 0 or len(records) == len(rows):
                        print("LESION", name, len(records), "/", len(rows), flush=True)
            records.sort(key=lambda r: r["image_id"])
            path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8")
            fields = sorted({k for r in records for k in r})
            with path.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
        assert {r["image_id"] for r in records} == {r["image_id"] for r in rows}
        report["methods"][name] = summarize(records)
        (OUTPUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print("LESION SUMMARY", [(n, round(v["native"]["macro_dice"], 4)) for n, v in report["methods"].items()], flush=True)


if __name__ == "__main__":
    main()
