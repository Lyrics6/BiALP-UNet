"""Frozen V6 tasks 1-5 interface; no background/PCA inference in this adapter.

V6's original hemorrhage() and conservative_fill() are reused unchanged. The
inherited combined process() is deliberately replaced by its basic stages.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "centers")]

import cv2
import numpy as np
import torch
from PIL import Image
from hemorrhage_v6 import HemorrhageDiscriminator
from retina_v5 import conservative_fill
from retinal_vessels.segmentation import VesselSegmenter
from retinal_vessels.repair import fill_vessels
from team_api_v6 import TeamModuleV6
from retina_centers.submission_centers import SubmissionCenterDetector


def verify_assets():
    manifest = json.loads((ROOT / "frozen_manifest.json").read_text(encoding="utf8"))
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"Frozen V6 file changed: {entry['path']}")
    return manifest


class V6Basic(TeamModuleV6):
    """Only the existing V6 vessel correction and filling, using pre-fill HE."""

    def __init__(self):
        self.root = ROOT / "runtime"
        self.config = json.loads((self.root / "he_v6/config.json").read_text(encoding="utf8"))
        self.config_hash = hashlib.sha256((self.root / "he_v6/config.json").read_bytes()).hexdigest()
        weight = self.root / "he_v6/hemorrhage_discriminator.joblib"
        with weight.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == self.config["model_sha256"]
        self.he = HemorrhageDiscriminator(weight)
        self.vessels = VesselSegmenter(self.root / "models/vessel_ensemble.joblib", n_jobs=4)

    def process(self, normalized_rgb, fov_mask, original_rgb=None, matrix=None):
        if original_rgb is None or matrix is None:
            raise ValueError("The frozen baseline requires original RGB + original-to-canvas matrix (native1280 mode)")
        source = np.asarray(normalized_rgb)
        fov = np.asarray(fov_mask, bool)
        if source.dtype != np.uint8 or source.shape != (762, 1024, 3) or fov.shape != source.shape[:2]:
            raise ValueError("Expected RGB uint8 1024x762 canvas and matching FOV")
        he = self.hemorrhage(source, fov, original_rgb, matrix)
        vessel = self.vessels.predict(source, fov)
        base_fill = conservative_fill(source, vessel["vessel_mask"], fov)
        corrected = vessel["vessel_mask"] & ~he["hemorrhage_protection_mask"]
        repair = base_fill["repair_mask"] & ~he["hemorrhage_protection_mask"]
        filled = fill_vessels(source, repair, fov, dilation_radius=0)
        score = vessel["score"].copy()
        score[he["hemorrhage_protection_mask"]] = 0
        if not np.array_equal(filled["filled_rgb"][~filled["repair_mask"]], source[~filled["repair_mask"]]):
            raise AssertionError("Pixels outside repair mask changed")
        return dict(normalized_rgb=source.copy(), vessel_mask=corrected, vessel_score=score,
                    protection_mask=base_fill["protection_mask"], **filled, **he)


class Upstream:
    """Image-only entry point compatible with downstream preparation scripts."""

    def __init__(self, device="cpu"):
        self.manifest = verify_assets()
        self.version = self.manifest["version"]
        self.manifest_sha256 = hashlib.sha256((ROOT / "frozen_manifest.json").read_bytes()).hexdigest()
        cv2.setNumThreads(1)
        torch.set_num_threads(4)
        spec = importlib.util.spec_from_file_location("basic_v6_frozen_preprocess", ROOT / "preprocess.py")
        self.prep = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.prep)
        self.cfg = json.loads((ROOT / "reference/config.json").read_text(encoding="utf8"))
        self.reference = Image.open(ROOT / "reference/reference.png").convert("RGB")
        self.refmask = Image.open(ROOT / "reference/reference_mask.png")
        self.centers = SubmissionCenterDetector(device=device)
        self.vessels = V6Basic()

    def run(self, path):
        with Image.open(path) as image:
            image = image.convert("RGB")
            rgb = np.asarray(image).copy()
            prediction = self.centers.detect(rgb[:, :, ::-1].copy())
            centers = np.array([prediction.od_center, prediction.fovea_center])
            matrix = self.prep.transform(centers, self.cfg["canvas_centers_xy"])
            aligned = self.prep.warp(image, matrix, tuple(self.cfg["canvas_wh"]))
            fov = self.prep.warp(self.prep.fov(image), matrix, tuple(self.cfg["canvas_wh"]), True)
            normalized, color = self.prep.normalize(aligned, self.reference, fov, self.refmask)
            source, mask = np.asarray(normalized).copy(), np.asarray(fov) > 127
            result = self.vessels.process(source, mask, rgb, matrix)
        return dict(normalized=source, filled=result["filled_rgb"], fov=mask,
                    matrix=matrix, centers=centers, vessel_mask=result["vessel_mask"],
                    repair_mask=result["repair_mask"], vessel_score=result["vessel_score"],
                    hemorrhage_score=result["hemorrhage_score"], hemorrhage_mask=result["hemorrhage_mask"],
                    hemorrhage_protection_mask=result["hemorrhage_protection_mask"],
                    color=color, vessel_fraction=float(result["vessel_mask"][mask].mean()),
                    original_size=list(image.size), basic_version=self.version,
                    basic_manifest_sha256=self.manifest_sha256,
                    hemorrhage_mode=result["hemorrhage_mode"],
                    center_review_reasons=list(prediction.review_reasons),
                    outside_repair_max_abs_change=result["outside_repair_max_abs_change"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        manifest = verify_assets()
        print(json.dumps(dict(version=manifest["version"], verified_files=len(manifest["files"])), ensure_ascii=False))
    else:
        parser.error("Use --verify or import Upstream")


if __name__ == "__main__":
    main()
