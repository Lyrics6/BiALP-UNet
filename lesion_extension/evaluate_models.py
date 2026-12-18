"""Development-only evaluation, common image scoring and fixed score fusions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from methods import ROOT, MODELS, digest, init_worker, read, score_worker

EVAL = ROOT / "evaluation_round1"
NAMES = ["normal_pca", "paper3", "paper4", "source_pca", "he", "source_he"]
VARIANTS = ["normal_pca96", "source_pca96", "source_he96"]
SPATIAL = ["spatial_pca", "spatial_he"]
SPLIT = "dev"
FIELDS = ["image_id", "role", "source_dataset", "label", "image_raw", "image_score", "prediction",
          "analysis_coverage", "analysis_pixels", "threshold_pixels", "seconds", "warnings"]


def csv_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(name, workers):
    manifest = "active_manifest_v2.json" if SPLIT == "dev" else "heldout_manifest_v2.json"
    role = "dev" if SPLIT == "dev" else "round_holdout"
    rows = [r for r in read(ROOT / manifest)["rows"] if r["role"] == role]
    calibration = read(MODELS / name / "calibration.json")
    assert calibration["protocol_sha256"] == digest(ROOT / "protocol_v2.json")
    EVAL.mkdir(parents=True, exist_ok=True)
    path, meta_path = EVAL / f"{name}.csv", EVAL / f"{name}_identity.json"
    identity = dict(method=name, protocol_sha256=digest(ROOT / "protocol_v2.json"),
                    calibration_sha256=digest(MODELS / name / "calibration.json"))
    if meta_path.exists():
        assert read(meta_path) == identity, "Model or calibration changed; use a new evaluation folder"
    else:
        assert not path.exists()
        meta_path.write_text(json.dumps(identity, indent=2), encoding="utf8")
    previous = csv_rows(path)
    done = {r["image_id"] for r in previous}
    assert len(done) == len(previous)
    remaining = [r for r in rows if r["image_id"] not in done]
    if not remaining:
        print("RETAIN EVAL", name, len(done), flush=True)
        return
    new = not path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(name,)) as pool:
            jobs = [pool.submit(score_worker, (row, False)) for row in remaining]
            for job in as_completed(jobs):
                record = job.result()
                record["image_score"] = record["image_raw"] / calibration["pixel_scale_q995"]
                record["prediction"] = int(record["image_score"] > calibration["image_threshold_q95"])
                record["warnings"] = ";".join(record["warnings"])
                writer.writerow(record)
                stream.flush()
                done.add(record["image_id"])
                if len(done) % 16 == 0 or len(done) == len(rows):
                    print("EVAL", name, len(done), "/", len(rows), flush=True)


def metrics(rows, score_key="image_score", threshold=None):
    output = {}
    sources = sorted({r["source_dataset"] for r in rows})
    for source in sources + ["pooled"]:
        subset = rows if source == "pooled" else [r for r in rows if r["source_dataset"] == source]
        y = np.array([int(r["label"]) for r in subset])
        score = np.array([float(r[score_key]) for r in subset])
        pred = score > threshold if threshold is not None else np.array([int(r["prediction"]) for r in subset], dtype=bool)
        output[source] = dict(n=len(y), abnormal=int(y.sum()), normal=int((y == 0).sum()),
                              auc=float(roc_auc_score(y, score)), ap=float(average_precision_score(y, score)),
                              sensitivity=float(pred[y == 1].mean()), specificity=float((~pred[y == 0]).mean()),
                              tp=int((pred & (y == 1)).sum()), fn=int((~pred & (y == 1)).sum()),
                              tn=int((~pred & (y == 0)).sum()), fp=int((pred & (y == 0)).sum()))
    return dict(by_source=output, macro_source_auc=float(np.mean([output[s]["auc"] for s in sources])))


def fusion_group(report, rows_by_name, expected, members, prefix=""):
    # Fixed, label-free fusion: standardize on normal calibration only,
    # then equal mean or max over the five distinct single branches.
    cal = {name: read(MODELS / name / "calibration.json")["records"] for name in members}
    cal_ids = sorted(r["image_id"] for r in cal[members[0]])
    dev_ids = sorted(expected)
    matrices = {}
    for split, ids in (("cal", cal_ids), ("dev", dev_ids)):
        columns = []
        for name in members:
            reference = np.array([float(r["image_score"]) for r in cal[name]])
            records = cal[name] if split == "cal" else rows_by_name[name]
            lookup = {r["image_id"]: float(r["image_score"]) for r in records}
            columns.append((np.array([lookup[k] for k in ids]) - reference.mean()) / max(float(reference.std()), 1e-6))
        matrices[split] = np.stack(columns, axis=1)
    templates = {r["image_id"]: r for r in rows_by_name["he"]}
    for name, reduction in ((f"fusion{prefix}_mean_z", np.mean), (f"fusion{prefix}_max_z", np.max)):
        cal_score = reduction(matrices["cal"], axis=1)
        dev_score = reduction(matrices["dev"], axis=1)
        threshold = float(np.quantile(cal_score, .95))
        fused = []
        for key, value in zip(dev_ids, dev_score):
            row = dict(templates[key])
            row.update(image_raw=float(value), image_score=float(value), prediction=int(value > threshold),
                       analysis_coverage="", analysis_pixels="", threshold_pixels="")
            fused.append(row)
        with (EVAL / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(fused)
        report["methods"][name] = dict(**metrics(fused), members=members, image_threshold=threshold,
                                        fusion_scope="Image-level only; no new pixel-localization claim")
        (EVAL / f"{name}_calibration.json").write_text(json.dumps(dict(members=members, threshold=threshold,
            reference_calibration_scores={n: [float(r["image_score"]) for r in cal[n]] for n in members}), indent=2), encoding="utf8")


def summary():
    rows_by_name = {name: csv_rows(EVAL / f"{name}.csv") for name in NAMES}
    manifest = "active_manifest_v2.json" if SPLIT == "dev" else "heldout_manifest_v2.json"
    role = "dev" if SPLIT == "dev" else "round_holdout"
    expected = {r["image_id"] for r in read(ROOT / manifest)["rows"] if r["role"] == role}
    for name, rows in rows_by_name.items():
        assert {r["image_id"] for r in rows} == expected, f"Incomplete scores: {name}"
    report = dict(protocol_sha256=digest(ROOT / "protocol_v2.json"), scope="Development set only" if SPLIT == "dev" else "Locked round holdout: RFMiD only; historical exposure disclosed in protocol",
                  primary="Mean of within-source IDRiD and RFMiD ROC AUC", methods={})
    for name, rows in rows_by_name.items():
        report["methods"][name] = metrics(rows)
        report["methods"][name]["mean_analysis_coverage"] = float(np.mean([float(r["analysis_coverage"]) for r in rows]))
        report["methods"][name]["warning_counts"] = {w: sum(r["warnings"] == w for r in rows) for w in sorted({r["warnings"] for r in rows})}
    fusion_group(report, rows_by_name, expected, ["normal_pca", "paper3", "paper4", "source_pca", "he"])
    if all(n in rows_by_name for n in VARIANTS):
        fusion_group(report, rows_by_name, expected, ["normal_pca96", "paper3", "paper4", "source_pca96", "he"], "96")
    ranking = sorted(report["methods"], key=lambda n: report["methods"][n]["macro_source_auc"], reverse=True)
    report["ranking"] = ranking
    if SPLIT == "dev":
        report["selection"] = dict(provisional_winner=ranking[0], selection_set="dev", heldout_used=False,
                                    note="Small developmental cohort; tiny AUC differences do not establish generalization")
    else:
        report["selection"] = read(ROOT / "selection_lock.json")
    (EVAL / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print("DEVELOPMENT RANKING", [(n, round(report["methods"][n]["macro_source_auc"], 4)) for n in ranking], flush=True)


def main():
    global EVAL, SPLIT, NAMES
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=NAMES + VARIANTS + SPATIAL + ["all", "summary"], required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--include-rank96", action="store_true")
    parser.add_argument("--include-spatial", action="store_true")
    args = parser.parse_args()
    SPLIT = args.split
    if args.include_rank96:
        NAMES = NAMES + VARIANTS
    if args.include_spatial:
        NAMES = NAMES + SPATIAL
    if SPLIT == "holdout":
        assert (ROOT / "selection_lock.json").exists(), "Lock development selection before holdout inference"
        EVAL = ROOT / "evaluation_holdout"
    if args.method == "summary":
        summary()
    else:
        for name in NAMES if args.method == "all" else [args.method]:
            evaluate(name, args.workers)
        if args.method == "all":
            summary()


if __name__ == "__main__":
    main()
