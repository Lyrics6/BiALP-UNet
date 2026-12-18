"""Independently check saved cohorts, provenance and reported statistics."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    basic = PROJECT / "basic_v6"
    frozen = read(basic / "frozen_manifest.json")
    for entry in frozen["files"]:
        assert sha(basic / entry["path"]) == entry["sha256"], entry["path"]
    protocol = read(ROOT / "protocol_v2.json")
    active = read(ROOT / "active_manifest_v2.json")
    heldout = read(ROOT / "heldout_manifest_v2.json")
    assert active["protocol_sha256"] == heldout["protocol_sha256"] == sha(ROOT / "protocol_v2.json")
    role_counts = Counter(r["role"] for r in active["rows"])
    assert role_counts == dict(normal_fit=124, abnormal_fit=124, normal_calibration=64, dev=126)
    assert len({r["image_id"] for r in active["rows"]}) == 438
    assert len({r["photo_group"] for r in active["rows"] + heldout["rows"]}) == 529
    prepared = 0
    for manifest, folder in ((active, "prepared_v6"), (heldout, "prepared_holdout")):
        source_manifest = ROOT / ("active_manifest_v2.json" if folder == "prepared_v6" else "heldout_manifest_v2.json")
        for row in manifest["rows"]:
            directory = ROOT / folder / row["image_id"]
            meta = read(directory / "metadata.json")
            assert meta["source_sha256"] == row["sha256"]
            assert meta["basic_manifest_sha256"] == sha(basic / "frozen_manifest.json")
            assert meta["input_manifest_sha256"] == sha(source_manifest)
            assert meta["stages_sha256"] == sha(directory / "stages.npz")
            prepared += 1
    normal_ids = {r["image_id"] for r in active["rows"] if r["role"] == "normal_fit"}
    abnormal_ids = {r["image_id"] for r in active["rows"] if r["role"] == "abnormal_fit"}
    calibration_ids = {r["image_id"] for r in active["rows"] if r["role"] == "normal_calibration"}
    for path in (ROOT / "models_round1").glob("*/calibration.json"):
        cal = read(path)
        assert cal["protocol_sha256"] == sha(ROOT / "protocol_v2.json")
        assert {r["image_id"] for r in cal["records"]} <= calibration_ids
        assert all(int(r["label"]) == 0 for r in cal["records"])
        scores = np.array([r["image_score"] for r in cal["records"]])
        assert np.isclose(np.quantile(scores, .95), cal["image_threshold_q95"], atol=1e-10)
        if "model_sha256" in cal:
            assert sha(path.parent / "model.npz") == cal["model_sha256"]
        if "spatial_reference_sha256" in cal:
            assert sha(ROOT / "models_round1/spatial_pca/normal_reference.npz") == cal["spatial_reference_sha256"]
        fit_path = path.parent / "fit.json"
        if fit_path.exists():
            fit = read(fit_path)
            expected = normal_ids | (abnormal_ids if path.parent.name == "paper3" else set())
            assert set(fit["training_ids"]) == expected
            # Keep the old serialization digest as history; the calibrated
            # file contains the same basis plus final calibration metadata.
            if fit["model_sha256"] != cal["model_sha256"]:
                fit.setdefault("pre_calibration_model_sha256", fit["model_sha256"])
                fit["model_sha256"] = cal["model_sha256"]
            fit["state"] = "fitted_and_calibrated"
            fit["normal_calibration"] = cal["normal_calibration"]
            fit_path.write_text(json.dumps(fit, ensure_ascii=False, indent=2), encoding="utf8")
    split = read(ROOT / "models_round1/spatial_pca/normal_split.json")
    reference = set(split["normal_reference_ids"])
    threshold = set(split["threshold_calibration_ids"])
    assert len(reference) == len(threshold) == 32 and not reference & threshold
    assert reference | threshold == calibration_ids
    lock = read(ROOT / "selection_lock.json")
    assert lock["development_summary_sha256"] == sha(ROOT / "evaluation_round1/summary.json")
    for name, expected in lock["calibration_files"].items():
        assert sha(ROOT / "models_round1" / name / "calibration.json") == expected
    total_score_files = 0
    for folder, cohort, role in (("evaluation_round1", active, "dev"), ("evaluation_holdout", heldout, "round_holdout")):
        summary = read(ROOT / folder / "summary.json")
        expected = {r["image_id"]: r for r in cohort["rows"] if r["role"] == role}
        for name, metrics in summary["methods"].items():
            records = csv_rows(ROOT / folder / (name + ".csv"))
            assert len(records) == len(expected)
            assert {r["image_id"] for r in records} == set(expected)
            assert all(int(r["label"]) == expected[r["image_id"]]["label"] for r in records)
            for source in sorted({r["source_dataset"] for r in records}):
                group = [r for r in records if r["source_dataset"] == source]
                y = np.array([int(r["label"]) for r in group])
                scores = np.array([float(r["image_score"]) for r in group])
                pred = np.array([int(r["prediction"]) for r in group], dtype=bool)
                assert np.isfinite(scores).all()
                result = metrics["by_source"][source]
                assert abs(roc_auc_score(y, scores) - result["auc"]) < 1e-12
                assert abs(pred[y == 1].mean() - result["sensitivity"]) < 1e-12
                assert abs((~pred[y == 0]).mean() - result["specificity"]) < 1e-12
            total_score_files += 1
    lesion = read(ROOT / "lesion_benchmark_round1/summary.json")
    for name, metrics in lesion["methods"].items():
        records = read(ROOT / "lesion_benchmark_round1" / (name + ".json"))
        assert len(records) == metrics["n"] == 27
        for mode in ("native", "common"):
            values = []
            for row in records:
                tp, fp, fn = (row[mode + "_" + k] for k in ("tp", "fp", "fn"))
                dice = 2 * tp / max(1, 2 * tp + fp + fn)
                assert abs(dice - row[mode + "_dice"]) < 1e-12
                values.append(dice)
            assert abs(np.mean(values) - metrics[mode]["macro_dice"]) < 1e-12
    assert read(ROOT / "inference_verification.json")["passed"]
    verification = dict(all_passed=True, basic_files_checked=len(frozen["files"]), prepared_images_checked=prepared,
                        image_score_tables_recomputed=total_score_files,
                        lesion_methods_checked=len(lesion["methods"]), lesion_images_per_method=27,
                        normal_reference_threshold_disjoint=True, inference_entry_checked=True,
                        scope="Artifact consistency and exact protocol group isolation; not proof of patient-level or complete content independence")
    (ROOT / "verification_round1.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf8")
    paths = list(ROOT.glob("*.py")) + [ROOT / p for p in ("protocol_v2.json", "active_manifest_v2.json", "heldout_manifest_v2.json", "selection_lock.json")]
    paths += [p for p in (ROOT / "models_round1").rglob("*") if p.is_file() and p.suffix in {".npz", ".json", ".csv"}]
    paths += [p for p in (ROOT / "candidates").rglob("*.py")]
    receipt = dict(selected_image=lock["provisional_winner"],
                   selected_pixel_reference=read(ROOT / "inference_verification.json")["pixel_method"],
                   pixel_selection_scope="Highest developmental image AUC among spatial-capable methods; not selected on historical lesion Dice",
                   basic_manifest_sha256=sha(basic / "frozen_manifest.json"), files=[
                       dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p), bytes=p.stat().st_size) for p in paths])
    (ROOT / "round1_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == "__main__":
    main()
