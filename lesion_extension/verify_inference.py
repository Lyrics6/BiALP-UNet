"""Check new-image inference against an existing developmental prediction."""
from pathlib import Path
import csv
import json
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    lock = read(ROOT / "selection_lock.json")
    existing = ROOT / "inference_verification.json"
    if existing.exists():
        saved = read(existing)
        if saved["passed"] and saved["screen_method"] == lock["provisional_winner"]:
            print("RETAIN VERIFIED INFERENCE", saved["source_image_id"], flush=True)
            return
    row = next(r for r in read(ROOT / "active_manifest_v2.json")["rows"]
               if r["role"] == "dev" and r["label"] == 1 and r["source_dataset"] == "IDRiD")
    output = ROOT / "inference_demo"
    subprocess.run([sys.executable, str(ROOT / "predict.py"), "--input", row["image_path"], "--output", str(output)], check=True)
    folder = output / (Path(row["image_path"]).stem + "_" + row["sha256"][:8])
    result = read(folder / "prediction.json")
    with (ROOT / "evaluation_round1" / (lock["provisional_winner"] + ".csv")).open(encoding="utf-8-sig") as stream:
        reference = next(r for r in csv.DictReader(stream) if r["image_id"] == row["image_id"])
    assert np.isclose(result["image_score"], float(reference["image_score"]), rtol=1e-5, atol=1e-6)
    stage = next((folder / "prepared").glob("*/stages.npz"))
    checks = {}
    with np.load(stage, allow_pickle=False) as a, np.load(ROOT / "prepared_v6" / row["image_id"] / "stages.npz", allow_pickle=False) as b:
        for key in ("normalized", "filled", "fov", "matrix", "centers"):
            checks[key] = bool(np.array_equal(a[key], b[key]))
    assert all(checks.values())
    with Image.open(row["image_path"]) as source, Image.open(folder / "anomaly_mask_original.png") as mask:
        assert source.size == mask.size
        assert set(np.unique(np.asarray(mask))).issubset({0, 255})
    record = dict(source_image_id=row["image_id"], inference_folder=str(folder), screen_method=result["screen_method"],
                  pixel_method=result["pixel_method"], expected_development_score=float(reference["image_score"]),
                  actual_inference_score=result["image_score"], basic_stage_arrays_exact=checks,
                  original_mask_shape_verified=True, passed=True)
    existing.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf8")
    print("INFERENCE VERIFICATION PASSED", flush=True)


if __name__ == "__main__":
    main()
