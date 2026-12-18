"""Learn location-dependent normal residuals from a separate normal reference.

The existing normal-calibration cohort is split within each source: half for
spatial reference, half for final threshold calibration. No dev labels fitted.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import warnings

import numpy as np

from methods import ROOT, MODELS, Method, data, digest, read

MODEL = None


def initialize():
    global MODEL
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=2)
    MODEL = Method("normal_pca96")


def residual(row):
    result = MODEL.raw(row)
    array = result["score"].copy()
    array[~result["valid"]] = np.nan
    return array


def main():
    out = MODELS / "spatial_pca"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "normal_reference.npz"
    if target.exists():
        assert read(out / "normal_split.json")["protocol_sha256"] == digest(ROOT / "protocol_v2.json")
        print("RETAIN SPATIAL NORMAL REFERENCE", flush=True)
        return
    rows = [r for r in read(ROOT / "active_manifest_v2.json")["rows"] if r["role"] == "normal_calibration"]
    rng = np.random.default_rng(20261212)
    reference, threshold = [], []
    for source in ("IDRiD", "RFMiD"):
        group = sorted((r for r in rows if r["source_dataset"] == source), key=lambda r: r["image_id"])
        group = [group[i] for i in rng.permutation(len(group))]
        reference += group[:len(group) // 2]
        threshold += group[len(group) // 2:]
    assert len(reference) == len(threshold) == 32
    arrays = []
    with ProcessPoolExecutor(max_workers=3, initializer=initialize) as pool:
        for job in as_completed([pool.submit(residual, r) for r in reference]):
            arrays.append(job.result())
    stack = np.stack(arrays)
    observed = np.isfinite(stack).sum(0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        median = np.nanmedian(stack, axis=0)
        mad = np.nanmedian(np.abs(stack - median), axis=0)
    median = np.nan_to_num(median, nan=0.).astype(np.float32)
    scale = (1.4826 * np.nan_to_num(mad, nan=0.) + 2.).astype(np.float32)
    support = observed >= 8
    np.savez_compressed(target, median=median, scale=scale, support=support,
                        basis_sha256=np.array(digest(MODELS / "normal_pca96/model.npz")))
    split = dict(protocol_sha256=digest(ROOT / "protocol_v2.json"), normal_reference_ids=[r["image_id"] for r in reference],
                 threshold_calibration_ids=[r["image_id"] for r in threshold], reference_count=32, threshold_count=32,
                 score="max(0, (raw residual - normal location median) / (1.4826*MAD + 2 gray levels))",
                 minimum_normal_observations=8, support_pixels=int(support.sum()),
                 fitted_labels="Normal images only; no lesion masks or development abnormal labels",
                 purpose="Separate physiological spatial variability from abnormal residuals")
    (out / "normal_split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf8")
    print("SPATIAL REFERENCE DONE", json.dumps({k:v for k,v in split.items() if not k.endswith("_ids")}), flush=True)


if __name__ == "__main__":
    main()
