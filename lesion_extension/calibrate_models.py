"""Normal-only pixel and image calibration; development labels are not read."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import gc
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

from methods import ROOT, MODELS, Method, data, digest, init_worker, read, score_worker


def calibrate(name, workers):
    kind = {"normal_pca96": "normal_pca", "source_pca96": "source_pca", "source_he96": "source_he"}.get(name, name)
    rows = [r for r in read(ROOT / "active_manifest_v2.json")["rows"] if r["role"] == "normal_calibration"]
    if kind in {"spatial_pca", "spatial_he"}:
        ids = set(read(MODELS / "spatial_pca/normal_split.json")["threshold_calibration_ids"])
        rows = [r for r in rows if r["image_id"] in ids]
    assert rows and all(r["label"] == 0 for r in rows)
    directory = MODELS / name
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "calibration.json"
    if output.exists():
        prior = read(output)
        assert prior["protocol_sha256"] == digest(ROOT / "protocol_v2.json")
        print("RETAIN CALIBRATION", name, flush=True)
        return
    start = time.monotonic()
    if kind == "source_pca":
        from retina_v5 import SourcePreservingPCA
        model = SourcePreservingPCA(directory / "model.npz")
        arrays = [data(r, ("normalized", "fov", "vessel_mask")) for r in rows]
        config = model.calibrate([(a["normalized"], a["fov"], a["vessel_mask"]) for a in arrays],
                                 dict(protocol_sha256=digest(ROOT / "protocol_v2.json"),
                                      calibration_ids=[r["image_id"] for r in rows],
                                      training_scope="New normal-only basis, same fit cohort as other methods; frozen V6 corrected masks"))
        (directory / "v5_calibration.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf8")
        del arrays, model
        gc.collect()
    records = []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(name,)) as pool:
        jobs = [pool.submit(score_worker, (row, True)) for row in rows]
        for job in as_completed(jobs):
            records.append(job.result())
            if len(records) % 8 == 0 or len(records) == len(rows):
                print("CAL", name, len(records), "/", len(rows), flush=True)
    pixels = np.concatenate([r["values"] for r in records])
    pixel_q = max(1e-6, float(np.quantile(pixels, .995)))
    raw_scores = np.array([r["image_raw"] for r in records])
    native_threshold = pixel_q
    if kind == "normal_pca":
        model = Method(name).model
        model.threshold = max(2., pixel_q)
        model.calibration_count = len(rows)
        model.image_review_threshold = float(np.quantile(raw_scores, .95))
        model.save(directory / "model.npz")
        native_threshold = model.threshold
    elif kind == "paper4":
        model = Method(name).model
        model.thresholds = dict(score=pixel_q)
        for key in ("stage1_score", "single_sc_score"):
            model.thresholds[key] = max(1e-6, float(np.quantile(np.concatenate([r["extras"][key] for r in records]), .995)))
        model.calibration_metadata = dict(normal_calibration_count=len(rows), quantile=.995,
                                         calibration_ids=[r["image_id"] for r in rows],
                                         thresholds=model.thresholds, normal_only=True,
                                         records=[r["metadata"] for r in records])
        model.save(directory / "model.npz")
    elif kind == "he":
        native_threshold = .775
    elif kind == "source_pca":
        native_threshold = read(directory / "v5_calibration.json")["threshold"]
    elif kind in {"source_he", "spatial_he"}:
        native_threshold = 1.
    image_threshold = float(np.quantile(raw_scores / pixel_q, .95))
    cleaned = []
    for record in records:
        clean = {k: v for k, v in record.items() if k not in {"values", "extras", "metadata"}}
        clean["image_score"] = record["image_raw"] / pixel_q
        cleaned.append(clean)
    metadata = dict(method=name, normal_calibration=len(rows),
                    pixel_scale_q995=pixel_q, native_pixel_candidate_threshold=native_threshold,
                    image_threshold_q95=image_threshold, image_rule="top 1% mean / normal pixel q995; image threshold normal image q95",
                    protocol_sha256=digest(ROOT / "protocol_v2.json"),
                    basic_manifest_sha256=digest(ROOT.parent / "basic_v6/frozen_manifest.json"),
                    normal_calibration_exceedance=float(np.mean(raw_scores / pixel_q > image_threshold)),
                    seconds=round(time.monotonic() - start, 2),
                    records=sorted(cleaned, key=lambda r: r["image_id"]))
    if (directory / "model.npz").exists():
        metadata["model_sha256"] = digest(directory / "model.npz")
    if kind in {"spatial_pca", "spatial_he"}:
        metadata["spatial_reference_sha256"] = digest(MODELS / "spatial_pca/normal_reference.npz")
        metadata["normal_reference_count"] = 32
    output.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf8")
    print("CAL DONE", name, json.dumps({k: v for k, v in metadata.items() if k != "records"}, ensure_ascii=False), flush=True)
    del records, pixels
    gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["normal_pca", "paper3", "paper4", "source_pca", "he", "source_he", "normal_pca96", "source_pca96", "source_he96", "spatial_pca", "spatial_he", "all"], required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    names = ["normal_pca", "paper3", "paper4", "source_pca", "he", "source_he"] if args.method == "all" else [args.method]
    with threadpool_limits(limits=2):
        for name in names:
            calibrate(name, args.workers)


if __name__ == "__main__":
    main()
