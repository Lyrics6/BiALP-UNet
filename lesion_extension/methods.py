"""Common, label-free scoring adapters for the frozen round-1 experiment."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
MODELS = ROOT / "models_round1"
PREPARED = ROOT / "prepared_v6"
sys.path.insert(0, str(PROJECT / "basic_v6/runtime"))
sys.path.insert(0, str(ROOT / "candidates/paper4"))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


normal_api = module("round1_normal_pca", ROOT / "candidates/normal_pca.py")
paper3_api = module("round1_shared_noise", ROOT / "candidates/paper3/model.py")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def data(row, fields=("filled", "normalized", "fov", "vessel_mask", "hemorrhage_score")):
    heldout = row["role"] in {"round_holdout", "lesion_test"}
    folder = Path(row.get("prepared_root", ROOT / "prepared_holdout" if heldout else PREPARED)) / row["image_id"]
    meta = read(folder / "metadata.json")
    manifest = Path(row.get("preparation_manifest", ROOT / ("heldout_manifest_v2.json" if heldout else "active_manifest_v2.json")))
    if meta["input_manifest_sha256"] != digest(manifest):
        raise ValueError(f"Wrong preparation protocol: {row['image_id']}")
    if meta["basic_manifest_sha256"] != digest(PROJECT / "basic_v6/frozen_manifest.json"):
        raise ValueError(f"Wrong basic version: {row['image_id']}")
    if meta["source_sha256"] != row["sha256"]:
        raise ValueError(f"Wrong source image: {row['image_id']}")
    with np.load(folder / "stages.npz", allow_pickle=False) as archive:
        return {name: archive[name] for name in fields}


def top_mean(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size < 100:
        raise ValueError("Less than 100 analysis pixels")
    count = max(1, int(np.ceil(.01 * len(values))))
    return float(np.partition(values, -count)[-count:].mean())


def paper3_plane(filled, fov):
    box = (191, 119, 723, 648)
    size = (192, 192)
    plane = np.asarray(Image.fromarray(filled).crop(box).resize(size, Image.Resampling.BILINEAR))[:, :, 1] / 255.
    valid = np.asarray(Image.fromarray(np.uint8(fov) * 255).crop(box).resize(size, Image.Resampling.NEAREST)) > 0
    with Image.open(PROJECT / "basic_v6/reference/reference_mask.png") as im:
        reference = np.asarray(im.crop(box).resize(size, Image.Resampling.NEAREST)) > 0
    valid = binary_erosion(valid & reference, iterations=2)
    return plane.ravel(order="F"), valid.ravel(order="F")


class Method:
    def __init__(self, name):
        self.name = name
        self.kind = {"normal_pca96": "normal_pca", "source_pca96": "source_pca", "source_he96": "source_he"}.get(name, name)
        self.directory = MODELS / name
        kind = self.kind
        if kind == "normal_pca":
            self.model = normal_api.NormalBackgroundPCA.load(self.directory / "model.npz")
        elif kind == "paper3":
            self.model = paper3_api.SharedNoiseLRMF.load(self.directory / "model.npz")
            with np.load(self.directory / "layout.npz", allow_pickle=False) as layout:
                self.active = layout["active"]
        elif kind == "paper4":
            from irb2020 import IRBModel
            self.model = IRBModel.load(self.directory / "model.npz")
        elif kind in {"source_pca", "source_he"}:
            from retina_v5 import SourcePreservingPCA
            source = MODELS / ("source_pca96" if name.endswith("96") else "source_pca")
            self.model = SourcePreservingPCA(source / "model.npz", source / "v5_calibration.json")
        elif kind in {"spatial_pca", "spatial_he"}:
            self.model = normal_api.NormalBackgroundPCA.load(MODELS / "normal_pca96/model.npz")
            with np.load(MODELS / "spatial_pca/normal_reference.npz", allow_pickle=False) as archive:
                assert str(archive["basis_sha256"]) == digest(MODELS / "normal_pca96/model.npz")
                self.spatial_median, self.spatial_scale, self.spatial_support = [archive[k] for k in ("median", "scale", "support")]
        elif kind != "he":
            raise ValueError(name)
        calibration = self.directory / "calibration.json"
        if calibration.exists() and (self.directory / "model.npz").exists():
            expected = read(calibration).get("model_sha256")
            if expected and digest(self.directory / "model.npz") != expected:
                raise ValueError("Model weights changed after calibration")

    def raw(self, record, include_components=False):
        name = self.kind
        fields = {"normal_pca": ("filled", "fov"), "paper3": ("filled", "fov"),
                  "paper4": ("filled", "fov"), "he": ("hemorrhage_score", "fov"),
                  "source_pca": ("normalized", "fov", "vessel_mask"),
                  "source_he": ("normalized", "fov", "vessel_mask", "hemorrhage_score"),
                  "spatial_pca": ("filled", "fov"), "spatial_he": ("filled", "fov", "hemorrhage_score")}[name]
        values = data(record, fields)
        fov = values["fov"]
        metadata = {}
        extras = {}
        if name in {"spatial_pca", "spatial_he"}:
            _, residual, valid = self.model.reconstruct(values["filled"], fov)
            valid = valid & self.spatial_support
            score = np.maximum(0, (residual - self.spatial_median) / self.spatial_scale)
            score[~valid] = 0
            if name == "spatial_he":
                threshold = read(MODELS / "spatial_pca/calibration.json")["pixel_scale_q995"]
                score = np.maximum(score / threshold, values["hemorrhage_score"] / .775)
                valid = fov.copy()
        elif name == "normal_pca":
            _, score, valid = self.model.reconstruct(values["filled"], fov)
        elif name == "paper3":
            plane, observed = paper3_plane(values["filled"], fov)
            maps, _ = self.model.query(plane[self.active, None], observed[self.active, None])
            score = np.zeros(self.active.size, np.float32)
            valid = np.zeros(self.active.size, bool)
            score[self.active] = maps["lesion"][:, 0]
            valid[self.active] = observed[self.active]
            score, valid = score.reshape((192, 192), order="F"), valid.reshape((192, 192), order="F")
        elif name == "paper4":
            result = self.model.reconstruct(values["filled"], fov)
            score, valid = result["score"], result["analysis_mask"]
            metadata = result["metadata"]
            if include_components:
                extras = {k: result[k][valid] for k in ("stage1_score", "single_sc_score")}
        elif name == "he":
            score, valid = values["hemorrhage_score"], fov
        else:
            result = self.model.predict(values["normalized"], fov, values["vessel_mask"])
            score, valid = result["score"], result["valid_mask"]
            if name == "source_he":
                score = np.maximum(score / result["threshold"], values["hemorrhage_score"] / .775)
                valid = fov.copy()
        if name == "paper3":
            full = np.zeros(fov.shape, bool)
            resized = np.asarray(Image.fromarray(np.uint8(valid) * 255).resize((532, 529), Image.Resampling.NEAREST)) > 0
            full[119:648, 191:723] = resized
            coverage = float((full & fov).sum() / max(1, fov.sum()))
        else:
            coverage = float(valid.sum() / max(1, fov.sum()))
        return dict(score=np.asarray(score, np.float32), valid=np.asarray(valid, bool),
                    coverage=coverage, metadata=metadata, extras=extras)


WORKER_METHOD = None


def init_worker(name):
    global WORKER_METHOD
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=2)
    WORKER_METHOD = Method(name)


def score_worker(task):
    record, return_values = task
    import time
    start = time.monotonic()
    result = WORKER_METHOD.raw(record, include_components=return_values)
    values = result["score"][result["valid"]]
    out = dict(image_id=record["image_id"], role=record["role"], source_dataset=record["source_dataset"],
               label=record["label"], image_raw=top_mean(values),
               analysis_coverage=result["coverage"], analysis_pixels=int(result["valid"].sum()),
               seconds=round(time.monotonic() - start, 3), warnings=result["metadata"].get("warnings", []))
    calibration_file = MODELS / WORKER_METHOD.name / "calibration.json"
    out["threshold_pixels"] = (int(np.sum(values > read(calibration_file)["native_pixel_candidate_threshold"]))
                                if calibration_file.exists() else None)
    if return_values:
        out["values"] = values
        out["extras"] = result["extras"]
        out["metadata"] = result["metadata"]
    return out
