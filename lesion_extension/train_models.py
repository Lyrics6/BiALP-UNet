"""Fit each background model on the SAME V6-prepared normal cohort."""
from pathlib import Path
import argparse
import csv
import gc
import hashlib
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

from methods import ROOT, MODELS, data, digest, read, normal_api, paper3_api, paper3_plane


def fit(name):
    kind = {"normal_pca96": "normal_pca", "source_pca96": "source_pca"}.get(name, name)
    rows = read(ROOT / "active_manifest_v2.json")["rows"]
    normal = [r for r in rows if r["role"] == "normal_fit"]
    abnormal = [r for r in rows if r["role"] == "abnormal_fit"]
    out = MODELS / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "fit.json").exists():
        prior = read(out / "fit.json")
        assert prior["protocol_sha256"] == digest(ROOT / "protocol_v2.json")
        print("RETAIN FIT", name, flush=True)
        return
    start = time.monotonic()
    metadata = {}
    if kind == "paper3":
        columns, observed = [], []
        for row in normal + abnormal:
            d = data(row, ("filled", "fov"))
            x, m = paper3_plane(d["filled"], d["fov"])
            columns.append(x)
            observed.append(m)
        x, mask = np.stack(columns, 1), np.stack(observed, 1)
        n = len(normal)
        active = (mask[:, :n].sum(1) >= 5) & (mask[:, n:].sum(1) >= 2) & (mask.sum(1) >= 12)
        model = paper3_api.SharedNoiseLRMF(rank=6, max_iter=100, seed=20261212).fit(x[active], n, mask[active])
        model.save(out / "model.npz")
        np.savez_compressed(out / "layout.npz", active=active, roi=np.array([191, 119, 723, 648]), shape=np.array([192, 192]))
        with (out / "iterations.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=["iteration", "nll", "nll_per_observation", "improvement"])
            w.writeheader()
            w.writerows(model.history_)
        metadata.update(active_pixels=int(active.sum()), iterations=len(model.history_) - 1,
                        converged=bool(model.converged_), final_improvement=model.history_[-1].get("improvement"),
                        mixing=model.mixing_.tolist(), variance=model.variance_.tolist())
    else:
        field = "normalized" if kind == "source_pca" else "filled"
        inputs = [data(row, (field, "fov")) for row in normal]
        images, masks = [x[field] for x in inputs], [x["fov"] for x in inputs]
        if kind == "normal_pca":
            model = normal_api.NormalBackgroundPCA(wide=True, settings=dict(
                pca_max_rank=96 if name.endswith("96") else 32, pca_retained_variance=.95, em_iterations=3,
                support_min_normal_fraction=.25, border_erosion=3)).fit(images, masks)
            model.threshold = 2.
            model.calibration_count = 0
            model.image_review_threshold = 1.
            model.save(out / "model.npz")
            metadata.update(components=len(model.components), retained_variance=model.retained_variance)
        elif kind == "source_pca":
            from pca_extension import NormalPCA
            model = NormalPCA().fit(images, masks, max_components=96 if name.endswith("96") else 20)
            model.threshold = 2.  # Placeholder, unused by SourcePreservingPCA.reconstruct.
            model.save(out / "model.npz")
            metadata.update(components=len(model.components), retained_variance=sum(model.variance))
        elif kind == "paper4":
            from irb2020 import IRBModel, IRBConfig
            if (out / "model.npz").exists():
                model = IRBModel.load(out / "model.npz")
                expected_ids = [r["image_id"] for r in normal]
                expected_hashes = [hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest() for im in images]
                assert model.fit_metadata["training_ids"] == expected_ids
                assert model.fit_metadata["training_image_pixel_sha256"] == expected_hashes
                print("RECOVER EXISTING VERIFIED IRB FIT", flush=True)
            else:
                model = IRBModel(IRBConfig(**read(ROOT / "candidates/paper4/config.json"))).fit(images, masks, [r["image_id"] for r in normal])
                model.save(out / "model.npz")
            metadata.update(model.fit_metadata)
            metadata.pop("training_image_pixel_sha256", None)
            metadata.pop("training_ids", None)
        else:
            raise ValueError(name)
    summary = dict(method=name, state="fitted_not_calibrated", normal_fit=len(normal),
                   abnormal_fit=len(abnormal) if name == "paper3" else 0,
                   training_ids=[r["image_id"] for r in normal + (abnormal if name == "paper3" else [])],
                   protocol_sha256=digest(ROOT / "protocol_v2.json"),
                   basic_manifest_sha256=digest(ROOT.parent / "basic_v6/frozen_manifest.json"),
                   model_sha256=digest(out / "model.npz"), seconds=round(time.monotonic() - start, 2), **metadata)
    summary["training_code_sha256"] = digest(Path(__file__))
    summary["scoring_code_sha256"] = digest(ROOT / "methods.py")
    (out / "fit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print("FIT DONE", name, json.dumps({k:v for k,v in summary.items() if k not in {"training_ids"}}, ensure_ascii=False)[:1300], flush=True)
    gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["normal_pca", "paper3", "paper4", "source_pca", "normal_pca96", "source_pca96", "normal_models"], required=True)
    args = parser.parse_args()
    names = ["normal_pca", "paper4", "source_pca"] if args.method == "normal_models" else [args.method]
    with threadpool_limits(limits=2):
        for name in names:
            fit(name)


if __name__ == "__main__":
    main()
