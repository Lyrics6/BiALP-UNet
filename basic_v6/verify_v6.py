"""Verify the extracted basic stages against saved ORIGINAL V6 outputs."""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
from PIL import Image
from upstream_adapter import V6Basic, verify_assets
from team_api_v6 import TeamModuleV6


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def mask(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) > 127


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(r"D:\Temp\pkg_analysis_20261212\v6\retina_v6_hemorrhage"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids", default="IDRiD_002,IDRiD_083,IDRiD_367")
    args = parser.parse_args()
    manifest = verify_assets()
    module = V6Basic()
    original_module = TeamModuleV6(args.source)
    paths = sorted(p for p in (args.source / "v6_inputs20").iterdir() if (p / "geometry.json").exists())
    if args.ids:
        wanted = set(args.ids.split(","))
        paths = [p for p in paths if p.name in wanted]
        assert {p.name for p in paths} == wanted
    if args.limit:
        paths = paths[:args.limit]
    records = []
    for path in paths:
        start = time.monotonic()
        geo = json.loads((path / "geometry.json").read_text(encoding="utf8"))
        assert hashlib.sha256((path / "original.jpg").read_bytes()).hexdigest() == geo["source_sha256"]
        source = rgb(path / "normalized.png")
        before = source.copy()
        fov = mask(path / "fov.png")
        original = rgb(path / "original.jpg")
        result = module.process(source, fov, original, geo["matrix"])
        full = original_module.process(source, fov, original, geo["matrix"])
        prior = args.source / "v6_outputs20" / path.name
        checks = {}
        for key, name in (("vessel_mask", "vessel_mask_v6"),
                          ("repair_mask", "repair_mask_v6"), ("hemorrhage_mask", "hemorrhage_mask"),
                          ("hemorrhage_protection_mask", "hemorrhage_protection_mask")):
            expected = rgb(prior / f"{name}.png") if key == "filled_rgb" else mask(prior / f"{name}.png")
            checks[key] = bool(np.array_equal(expected, result[key]))
        checks["filled_rgb_full_api_same_runtime"] = bool(np.array_equal(full["filled_rgb"], result["filled_rgb"]))
        checks["vessel_mask_full_api_same_runtime"] = bool(np.array_equal(full["vessel_mask"], result["vessel_mask"]))
        checks["repair_mask_full_api_same_runtime"] = bool(np.array_equal(full["repair_mask"], result["repair_mask"]))
        archived_filled = rgb(prior / "filled_rgb_v6.png")
        difference = np.abs(archived_filled.astype(int) - result["filled_rgb"].astype(int))
        expected_score = np.load(prior / "hemorrhage_score.npy", allow_pickle=False)
        checks["hemorrhage_score"] = bool(np.allclose(expected_score, result["hemorrhage_score"], rtol=0, atol=1e-7))
        checks["source_unchanged"] = bool(np.array_equal(before, source))
        checks["outside_repair_unchanged"] = result["outside_repair_max_abs_change"] == 0
        row = dict(image_id=path.name, checks=checks, passed=all(checks.values()),
                   archive_filled_exact=bool(not difference.any()),
                   archive_filled_max_abs_difference=int(difference.max()),
                   archive_filled_changed_pixels=int(np.any(difference, axis=2).sum()),
                   seconds=round(time.monotonic() - start, 2))
        records.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    output = dict(version=manifest["version"], scope="V6 equivalence, not a disease-accuracy evaluation",
                  cases=len(records), all_passed=bool(records) and all(r["passed"] for r in records), records=records)
    archive = Path(__file__).parent / "verification_archived20.json"
    if archive.exists():
        old = json.loads(archive.read_text(encoding="utf8"))
        output["previous_archived20_check"] = dict(
            cases=old["cases"],
            all_masks_scores_and_preservation_match=all(
                value for row in old["records"] for key, value in row["checks"].items() if key != "filled_rgb"),
            archive_strict_filled_bytes_match_all=old["all_passed"],
            record_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    import cv2
    output["runtime_opencv"] = cv2.__version__
    output["interpretation"] = "Same-runtime original V6 and extracted basic stages must be byte-identical. Archived fill PNG differences are disclosed separately; masks and HE scores are checked directly against archives."
    (Path(__file__).parent / "verification.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf8")
    if not output["all_passed"]:
        raise SystemExit("V6 equivalence verification failed")


if __name__ == "__main__":
    main()
