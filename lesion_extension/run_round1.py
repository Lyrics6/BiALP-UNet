"""Monitor preparation and complete training/calibration/development scoring."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def state(stage, **extra):
    data = dict(stage=stage, updated_epoch=time.time(), **extra)
    (ROOT / "run_state.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(data, ensure_ascii=False), flush=True)


def wait_for(roles):
    rows = [r for r in json.loads((ROOT / "active_manifest_v2.json").read_text(encoding="utf8"))["rows"] if r["role"] in roles]
    start = time.monotonic()
    while True:
        count = sum((ROOT / "prepared_v6" / r["image_id"] / "metadata.json").exists() for r in rows)
        state("waiting_for_preparation", roles=roles, completed=count, total=len(rows))
        if count == len(rows):
            return
        if time.monotonic() - start > 14400:
            raise TimeoutError("Preparation did not complete within four hours")
        time.sleep(45)


def run(script, *args):
    state("running", script=script, arguments=args)
    subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, check=True)


def main():
    try:
        wait_for(["normal_fit"])
        run("train_models.py", "--method", "normal_models")
        wait_for(["abnormal_fit"])
        run("train_models.py", "--method", "paper3")
        wait_for(["normal_calibration"])
        run("calibrate_models.py", "--method", "all", "--workers", "3")
        wait_for(["dev"])
        run("evaluate_models.py", "--method", "all", "--workers", "3")
        state("development_comparison_complete", summary="evaluation_round1/summary.json")
    except Exception as exc:
        state("failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
