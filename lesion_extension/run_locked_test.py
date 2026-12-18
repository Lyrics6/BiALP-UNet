"""Lock the developmental selection before any round-holdout predictions."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, check=True)


def main():
    # This extra normal-only spatial control is finalized before the lock or
    # any held-out inference; the decision and normal split are saved.
    run("build_spatial_model.py")
    for method in ("spatial_pca", "spatial_he"):
        run("calibrate_models.py", "--method", method, "--workers", "3")
        run("evaluate_models.py", "--method", method, "--workers", "3")
    run("evaluate_models.py", "--method", "summary", "--include-rank96", "--include-spatial")
    dev = read(ROOT / "evaluation_round1/summary.json")
    lock = dict(provisional_winner=dev["selection"]["provisional_winner"], selection_set="dev",
                development_summary_sha256=sha(ROOT / "evaluation_round1/summary.json"),
                protocol_sha256=sha(ROOT / "protocol_v2.json"),
                calibration_files={p.parent.name: sha(p) for p in (ROOT / "models_round1").glob("*/calibration.json")},
                policy="No model reselection or threshold adjustment from held-out outcomes")
    path = ROOT / "selection_lock.json"
    if path.exists():
        assert read(path) == lock, "Existing selection lock differs"
    else:
        path.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf8")
    protocol = read(ROOT / "protocol_v2.json")
    rows = []
    for r in protocol["rows"]:
        if r["role"] == "round_holdout":
            rows.append(r)
        elif r["role"] == "historical_lesion_test":
            rows.append(dict(r, role="lesion_test", label=1))
    manifest = dict(scope="Locked RFMiD image holdout and historical IDRiD lesion benchmark; neither used for current model selection",
                    protocol_sha256=sha(ROOT / "protocol_v2.json"), rows=rows)
    path = ROOT / "heldout_manifest_v2.json"
    if path.exists():
        assert read(path) == manifest
    else:
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print("LOCKED", lock["provisional_winner"], "TEST INPUTS", len(rows), flush=True)
    run("prepare_parallel.py", "--manifest", str(path), "--output", str(ROOT / "prepared_holdout"), "--workers", "3")
    run("evaluate_models.py", "--method", "all", "--split", "holdout", "--workers", "3", "--include-rank96", "--include-spatial")
    run("evaluate_lesions.py", "--workers", "3")


if __name__ == "__main__":
    main()
