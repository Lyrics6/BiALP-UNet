"""Prepare lesion experiment inputs using the selected, frozen V6 baseline.

Requires an explicit manifest and output directory. Historical caches cannot
silently pass as V6 caches. This script never trains a lesion model.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "basic_v6"))
from upstream_adapter import Upstream


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf8"))
    rows = manifest["rows"]
    if args.limit:
        rows = rows[:args.limit]
    if not rows or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Manifest must contain nonempty, unique image IDs")
    manifest_sha = sha(args.manifest)
    engine = Upstream(device="cpu")
    root = args.output.resolve()
    records = []
    for row in rows:
        folder = (root / row["image_id"]).resolve()
        if folder == root or not folder.is_relative_to(root):
            raise ValueError("Image ID escapes output directory")
        source = Path(row["image_path"])
        source_sha = sha(source)
        if source_sha != row["sha256"]:
            raise ValueError(f"Input image changed: {row['image_id']}")
        cache, meta_path = folder / "stages.npz", folder / "metadata.json"
        expected = dict(source_sha256=source_sha, basic_version=engine.version,
                        basic_manifest_sha256=engine.manifest_sha256, input_manifest_sha256=manifest_sha)
        if cache.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf8"))
            if not all(meta.get(k) == value for k, value in expected.items()):
                raise ValueError(f"Cache provenance mismatch; use a fresh output directory: {folder}")
            if sha(cache) != meta.get("stages_sha256"):
                raise ValueError(f"Cached stages changed: {folder}")
            records.append(dict(image_id=row["image_id"], status="retained"))
            print(json.dumps(records[-1]), flush=True)
            continue
        start = time.monotonic()
        result = engine.run(source)
        assert result["filled"].shape == (762, 1024, 3)
        assert result["filled"].dtype == np.uint8
        assert result["fov"].shape == (762, 1024) and result["fov"].dtype == bool
        assert not np.any(result["repair_mask"] & result["hemorrhage_protection_mask"])
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {key: result[key] for key in (
            "normalized", "filled", "fov", "matrix", "centers", "vessel_mask", "repair_mask",
            "hemorrhage_score", "hemorrhage_mask", "hemorrhage_protection_mask")}
        np.savez_compressed(cache, **arrays)
        meta = dict(image_id=row["image_id"], role=row["role"], image_path=str(source), **expected,
                    stages_sha256=sha(cache), color=result["color"],
                    centers=result["centers"].tolist(), matrix=result["matrix"].tolist(),
                    original_size=result["original_size"], vessel_fraction=result["vessel_fraction"],
                    fov_pixels=int(result["fov"].sum()), hemorrhage_mode=result["hemorrhage_mode"],
                    center_review_reasons=result["center_review_reasons"],
                    outside_repair_max_abs_change=result["outside_repair_max_abs_change"],
                    seconds=round(time.monotonic() - start, 2))
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
        records.append(dict(image_id=row["image_id"], status="computed", seconds=meta["seconds"]))
        print(json.dumps(records[-1]), flush=True)
    root.mkdir(parents=True, exist_ok=True)
    summary = dict(basic_version=engine.version, basic_manifest_sha256=engine.manifest_sha256,
                   manifest=str(args.manifest.resolve()), input_manifest_sha256=manifest_sha,
                   manifest_scope=manifest.get("scope"), records=records)
    (root / "preparation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
