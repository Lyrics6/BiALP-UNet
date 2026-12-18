from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .detector import CenterDetector, read_image, write_image, METHOD_VERSION
from .triple import TripleCenterDetector
from .reporting import overlay, save_debug, write_csv, write_evaluation_report

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".ppm"}


def prediction_row(name, image_path, result):
    return {"image_id": name, "image_path": str(image_path), "status": "ok", "method_version": METHOD_VERSION,
            "width": result.image_size[0], "height": result.image_size[1],
            "od_x": result.od_center[0], "od_y": result.od_center[1],
            "fovea_x": result.fovea_center[0], "fovea_y": result.fovea_center[1],
            "estimated_od_radius": result.od_radius, "estimated_fov_diameter": result.fov_diameter,
            "od_response_score": result.od_score, "fovea_response_score": result.fovea_score,
            "review_reasons": ";".join(result.review_reasons), "error": ""}


def load_annotations(path: Path, split: str) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        needed = {"image_id", "image_path", "od_x", "od_y", "fovea_x", "fovea_y"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"Annotations require columns: {sorted(needed)}")
        rows = list(reader)
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image_id in annotations")
    for row in rows:
        if Path(row["image_id"]).name != row["image_id"] or any(c in row["image_id"] for c in '/\\:'):
            raise ValueError("image_id must be a simple filename identifier")
        for key in ["od_x", "od_y", "fovea_x", "fovea_y"]:
            value = float(row[key])
            if not np.isfinite(value):
                raise ValueError(f"Non-finite annotation: {row['image_id']} {key}")
    if split != "all":
        if any("split" not in r for r in rows):
            raise ValueError("A split column is required; use --split all for other datasets")
        rows = [r for r in rows if r["split"] == split]
    if not rows:
        raise ValueError(f"No images in split: {split}")
    return rows


def run(args) -> int:
    if args.fovea_method in {None,'neural'}:
        try:
            from .neural_cli import run as run_neural
        except ModuleNotFoundError as exc:
            if exc.name not in {'torch','torchvision'}:raise
            raise ValueError('默认双中心网络需要 requirements-heatmap.txt；请使用 .venv_heatmap\\Scripts\\python.exe，或用 --fovea-method combined 运行旧方法') from exc
        return run_neural(args)
    cv2.setNumThreads(args.threads)
    detector = (TripleCenterDetector(args.max_dimension) if args.fovea_method=='triple'
                else CenterDetector(args.max_dimension, fovea_method=args.fovea_method))
    args.fovea_method=detector.fovea_method
    output = args.output
    if args.command == "evaluate":
        annotations = load_annotations(args.annotations, args.split)
        jobs = [(r["image_id"], args.annotations.parent / r["image_path"], r) for r in annotations]
    else:
        if args.input.is_dir():
            found = args.input.rglob("*") if args.recursive else args.input.iterdir()
            # Exclude the output directory to avoid reprocessing previous overlays.
            paths = sorted(p for p in found if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                           and not p.resolve().is_relative_to(output.resolve()))
        else:
            paths = [args.input] if args.input.is_file() else []
        if not paths:
            raise ValueError("No input images found")
        jobs = []
        for p in paths:
            suffix = hashlib.sha1(str(p.relative_to(args.input) if args.input.is_dir() else p.name).encode()).hexdigest()[:8]
            jobs.append((p.stem + "_" + suffix, p, None))
    if args.limit:
        jobs = jobs[:args.limit]
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    start = time.perf_counter()
    with (output / "predictions.jsonl").open("w", encoding="utf8") as jsonl:
        for i, (name, path, truth) in enumerate(jobs):
            try:
                image = read_image(path)
                if truth:
                    for key in ["od", "fovea"]:
                        if not (0 <= float(truth[f"{key}_x"]) < image.shape[1] and 0 <= float(truth[f"{key}_y"]) < image.shape[0]):
                            raise ValueError(f"Annotation outside image: {key}")
                # Inference receives only the image. No GT point or mask is passed.
                result, debug = detector.detect(image, return_debug=True)
                row = prediction_row(name, path, result)
                arcade = debug['arcade_fit']
                row.update(fovea_method=args.fovea_method, arcade_applied=arcade['applied'],
                           arcade_angle_degrees=arcade['angle_used_degrees'],
                           arcade_fit_quality=arcade.get('confidence',0.))
                adjustment=debug['position_adjustment']
                row.update(calibration_applied=adjustment['calibration_applied'],
                           refinement_applied=adjustment['refinement_applied'],
                           calibration_movement_px=adjustment['calibration_movement_px'],
                           refinement_movement_px=adjustment['refinement_movement_px'])
                row["overlay_path"] = f"overlays/{name}.jpg"
                write_image(output / row["overlay_path"], overlay(image, result, truth))
                if args.debug:
                    save_debug(output, name, debug)
                if truth:
                    for key, pred in [("od", result.od_center), ("fovea", result.fovea_center)]:
                        gt = np.array([float(truth[f"{key}_x"]), float(truth[f"{key}_y"])])
                        error = float(np.linalg.norm(gt - pred))
                        row.update({f"gt_{key}_x": gt[0], f"gt_{key}_y": gt[1],
                                    f"{key}_error_px": error, f"{key}_error_fov": error / result.fov_diameter,
                                    f"{key}_error_diagonal": error / np.hypot(*result.image_size)})
                jsonl.write(json.dumps({"image_id": name, "image_path": str(path), "status": "ok", "method_version": METHOD_VERSION, "fovea_method": args.fovea_method, "arcade_applied": arcade['applied'],
                                       "position_adjustment": adjustment, **result.to_dict()}, ensure_ascii=False, allow_nan=False) + "\n")
            except (ValueError, OSError, cv2.error) as exc:
                row = {"image_id": name, "image_path": str(path), "status": "failed", "method_version": METHOD_VERSION, "error": str(exc)}
                jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{i+1}/{len(jobs)}] FAILED {name}: {exc}", flush=True)
            rows.append(row)
            if (i+1) % 25 == 0 or i+1 == len(jobs):
                print(f"[{i+1}/{len(jobs)}] elapsed {time.perf_counter()-start:.1f}s", flush=True)
    write_csv(output / "predictions.csv", rows)
    if args.command == "evaluate":
        summary = write_evaluation_report(output, rows, split=args.split, seconds=time.perf_counter()-start,
                                          source=args.annotations, max_dimension=args.max_dimension,
                                          fovea_method=args.fovea_method)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"Saved {len(rows)} records to {output.resolve()}")
    return int(any(r["status"] != "ok" for r in rows))


def main() -> int:
    parser = argparse.ArgumentParser(description="视盘中心与黄斑中心自动检测（原图 x,y 坐标）")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ["detect", "evaluate"]:
        sub = subparsers.add_parser(command)
        if command == "detect":
            sub.add_argument("--input", type=Path, required=True, help="Image or image directory")
            sub.add_argument("--recursive", action="store_true")
        else:
            sub.add_argument("--annotations", type=Path, default=Path("data/idrid/annotations.csv"))
            sub.add_argument("--split", choices=["development", "validation", "all"], default="validation")
        sub.add_argument("--output", type=Path, default=Path("results") / command)
        sub.add_argument("--debug", action="store_true", help="Export response maps (not probabilities)")
        sub.add_argument("--max-dimension", type=int, default=768)
        sub.add_argument("--fovea-method", choices=["neural","baseline","arcade","learned","refine","combined","triple"],
                         help="Default neural predicts both centers; combined and other modes retain traditional OD")
        sub.add_argument("--device",choices=['cpu','cuda'],help="Neural model device; automatically selected by default")
        sub.add_argument("--threads", type=int, default=2)
        sub.add_argument("--limit", type=int, help="Process only the first N selected images")
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("threads and limit must be positive")
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
