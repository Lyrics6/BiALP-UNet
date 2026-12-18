"""Original image -> frozen V6 -> selected screen + explicit lesion candidate.

Image-level fusion and pixel localization are reported separately. This entry
does not read disease labels or lesion annotations.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import cv2
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from methods import ROOT, MODELS, Method, digest, read, top_mean

sys.path.insert(0, str(ROOT.parent / "basic_v6"))
from upstream_adapter import Upstream


class Detector:
    def __init__(self):
        self.lock = read(ROOT / "selection_lock.json")
        self.screen_name = self.lock["provisional_winner"]
        dev = read(ROOT / "evaluation_round1/summary.json")
        if digest(ROOT / "evaluation_round1/summary.json") != self.lock["development_summary_sha256"]:
            raise ValueError("Development selection changed after the test lock")
        self.pixel_name = next(n for n in dev["ranking"] if not n.startswith("fusion"))
        self.engine = Upstream(device="cpu")
        self.methods = {}
        if self.screen_name.startswith("fusion"):
            self.fusion = read(ROOT / "evaluation_round1" / (self.screen_name + "_calibration.json"))
            self.members = self.fusion["members"]
        else:
            self.fusion = None
            self.members = [self.screen_name]
        self.calibrations = {}
        for name in set(self.members + [self.pixel_name]):
            cal_path = MODELS / name / "calibration.json"
            if digest(cal_path) != self.lock["calibration_files"][name]:
                raise ValueError("Calibration changed after model selection: " + name)
            self.calibrations[name] = read(cal_path)
            self.methods[name] = Method(name)

    def predict(self, source, output):
        source = Path(source).resolve()
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        key = source.stem + "_" + digest(source)[:8]
        record = dict(image_id=key, role="inference", label=None, source_dataset="user_input",
                      image_path=str(source), sha256=digest(source), prepared_root=str(output / "prepared"),
                      preparation_manifest=str(output / "input_manifest.json"))
        manifest = dict(scope="New image inference only; no labels used", rows=[record])
        manifest_path = output / "input_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
        stage = self.engine.run(source)
        folder = Path(record["prepared_root"]) / key
        folder.mkdir(parents=True, exist_ok=True)
        fields = ("normalized", "filled", "fov", "matrix", "centers", "vessel_mask", "repair_mask",
                  "hemorrhage_score", "hemorrhage_mask", "hemorrhage_protection_mask")
        np.savez_compressed(folder / "stages.npz", **{k: stage[k] for k in fields})
        meta = dict(source_sha256=record["sha256"], basic_manifest_sha256=stage["basic_manifest_sha256"],
                    basic_version=stage["basic_version"], input_manifest_sha256=digest(manifest_path))
        (folder / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
        branch_scores = {}
        for name in self.members:
            response = self.methods[name].raw(record)
            branch_scores[name] = top_mean(response["score"][response["valid"]]) / self.calibrations[name]["pixel_scale_q995"]
        if self.fusion:
            standardized = []
            for name in self.members:
                reference = np.asarray(self.fusion["reference_calibration_scores"][name])
                standardized.append((branch_scores[name] - reference.mean()) / max(float(reference.std()), 1e-6))
            screen_score = float(np.mean(standardized) if "_mean_" in self.screen_name else np.max(standardized))
            screen_threshold = float(self.fusion["threshold"])
        else:
            screen_score = branch_scores[self.screen_name]
            screen_threshold = self.calibrations[self.screen_name]["image_threshold_q95"]
        import evaluate_lesions as pixel_api
        pixel_api.MODEL = self.methods[self.pixel_name]
        pixel_api.CALIBRATION = self.calibrations[self.pixel_name]
        pixel = pixel_api.prediction(record)
        predicted = pixel["native"]
        np.save(output / "anomaly_score.npy", pixel["score"])
        Image.fromarray(np.uint8(predicted) * 255).save(output / "anomaly_mask_canvas.png")
        Image.fromarray(np.uint8(pixel["valid"]) * 255).save(output / "analysis_mask_canvas.png")
        Image.fromarray(stage["normalized"]).save(output / "normalized.png")
        Image.fromarray(stage["filled"]).save(output / "filled.png")
        with Image.open(source) as original:
            original = original.convert("RGB")
            projected = self.engine.prep.warp(Image.fromarray(np.uint8(predicted) * 255),
                                               np.linalg.inv(stage["matrix"]), original.size, True)
            original_mask = np.asarray(projected) > 0
            Image.fromarray(np.uint8(original_mask) * 255).save(output / "anomaly_mask_original.png")
            overlay = np.asarray(original).copy()
            overlay[original_mask] = (.45 * overlay[original_mask] + .55 * np.array([255, 30, 30])).astype(np.uint8)
            Image.fromarray(overlay).save(output / "overlay_original.jpg", quality=94)
        result = dict(source=str(source), source_sha256=record["sha256"],
                      screen_method=self.screen_name, image_score=screen_score, image_threshold=screen_threshold,
                      image_review=bool(screen_score > screen_threshold), branch_scores=branch_scores,
                      pixel_method=self.pixel_name, pixel_scope="Native candidate postprocessing, not an image-fusion pixel mask",
                      candidate_pixels=int(predicted.sum()), analysis_coverage=pixel["coverage"],
                      basic_version=stage["basic_version"], basic_manifest_sha256=stage["basic_manifest_sha256"],
                      centers_original_xy=stage["centers"].tolist(), original_to_canvas_matrix=stage["matrix"].tolist(),
                      center_review_reasons=stage["center_review_reasons"],
                      interpretation="Anomaly candidates and ranking score, not a disease type or disease probability",
                      mask_resolution="Computed in aligned 1024x762 canvas, projected back with nearest interpolation")
        (output / "prediction.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "new_predictions")
    args = parser.parse_args()
    sources = [args.input] if args.input.is_file() else sorted(p for p in args.input.iterdir()
              if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"})
    if not sources:
        raise ValueError("No image files")
    with threadpool_limits(limits=2):
        detector = Detector()
        for source in sources:
            folder = args.output / (source.stem + "_" + digest(source)[:8])
            result = detector.predict(source, folder)
            print(json.dumps(dict(image=source.name, output=str(folder), score=result["image_score"],
                                  review=result["image_review"], pixel_method=result["pixel_method"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
