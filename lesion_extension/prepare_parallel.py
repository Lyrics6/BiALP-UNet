"""Resumable parallel raw-image preparation, always using frozen V6."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
ENGINE = None
OUTPUT = None
INPUT_SHA = None


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def initialize(output, input_sha):
    global ENGINE, OUTPUT, INPUT_SHA
    sys.path.insert(0, str(ROOT.parent / "basic_v6"))
    from upstream_adapter import Upstream
    ENGINE = Upstream(device="cpu")
    OUTPUT = Path(output).resolve()
    INPUT_SHA = input_sha


def prepare(row):
    folder = (OUTPUT / row["image_id"]).resolve()
    if folder == OUTPUT or not folder.is_relative_to(OUTPUT):
        raise ValueError("Image ID escapes output directory")
    expected = dict(source_sha256=row["sha256"], basic_version=ENGINE.version,
                    basic_manifest_sha256=ENGINE.manifest_sha256, input_manifest_sha256=INPUT_SHA)
    cache, meta_path = folder / "stages.npz", folder / "metadata.json"
    if cache.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf8"))
        if not all(meta.get(k) == v for k, v in expected.items()) or sha(cache) != meta.get("stages_sha256"):
            raise ValueError(f"Cache provenance mismatch: {folder}")
        return dict(image_id=row["image_id"], status="retained", role=row["role"], seconds=0.)
    source = Path(row["image_path"])
    if sha(source) != row["sha256"]:
        raise ValueError(f"Raw image changed: {source}")
    start = time.monotonic()
    result = ENGINE.run(source)
    assert result["filled"].shape == (762, 1024, 3) and result["filled"].dtype == np.uint8
    assert not np.any(result["repair_mask"] & result["hemorrhage_protection_mask"])
    folder.mkdir(parents=True, exist_ok=True)
    keys = ("normalized", "filled", "fov", "matrix", "centers", "vessel_mask", "repair_mask",
            "hemorrhage_score", "hemorrhage_mask", "hemorrhage_protection_mask")
    with (folder / "stages.partial").open("wb") as stream:
        np.savez_compressed(stream, **{k: result[k] for k in keys})
    (folder / "stages.partial").replace(cache)
    meta = dict(image_id=row["image_id"], role=row["role"], source_dataset=row["source_dataset"],
                label=row["label"], image_path=str(source), **expected,
                stages_sha256=sha(cache), color=result["color"], centers=result["centers"].tolist(),
                matrix=result["matrix"].tolist(), original_size=result["original_size"],
                fov_pixels=int(result["fov"].sum()), vessel_fraction=result["vessel_fraction"],
                hemorrhage_mode=result["hemorrhage_mode"], center_review_reasons=result["center_review_reasons"],
                outside_repair_max_abs_change=result["outside_repair_max_abs_change"],
                seconds=round(time.monotonic() - start, 2), geometry_mode="fresh_frozen_CPU_centers")
    (folder / "metadata.partial").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    (folder / "metadata.partial").replace(meta_path)
    return dict(image_id=row["image_id"], status="computed", role=row["role"], seconds=meta["seconds"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "active_manifest_v2.json")
    parser.add_argument("--output", type=Path, default=ROOT / "prepared_v6")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding="utf8"))["rows"]
    priority = {"normal_fit": 0, "abnormal_fit": 1, "normal_calibration": 2, "dev": 3}
    rows = sorted(rows, key=lambda r: (priority.get(r["role"], 4), r["image_id"]))
    if args.limit:
        rows = rows[:args.limit]
    assert len(rows) == len({r["image_id"] for r in rows}) and rows
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(str(args.output), sha(args.manifest))) as pool:
        jobs = {pool.submit(prepare, row): row["image_id"] for row in rows}
        for future in as_completed(jobs):
            record = future.result()
            records.append(record)
            progress = dict(total=len(rows), completed=len(records), elapsed_seconds=round(time.monotonic() - start, 1),
                            last=record, manifest=str(args.manifest), input_manifest_sha256=sha(args.manifest))
            (args.output / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf8")
            if len(records) % 4 == 0 or len(records) == len(rows):
                print(json.dumps(progress, ensure_ascii=False), flush=True)
    summary = dict(input_manifest_sha256=sha(args.manifest), total=len(records), records=records,
                   elapsed_seconds=round(time.monotonic() - start, 1), all_completed=True)
    (args.output / "preparation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
