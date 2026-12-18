"""Finish the declared rank ablation, then lock and test all fixed candidates."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    print("ABLATION RUN", script, *args, flush=True)
    subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, check=True)


def wait_core(target):
    start = time.monotonic()
    while True:
        state = json.loads((ROOT / "run_state.json").read_text(encoding="utf8"))
        if state["stage"] == "failed":
            raise RuntimeError(state)
        ready = state["stage"] == "development_comparison_complete"
        if target == "calibrated":
            ready = ready or all((ROOT / "models_round1" / n / "calibration.json").exists()
                                 for n in ("normal_pca", "paper3", "paper4", "source_pca", "he", "source_he"))
        if ready:
            return
        if time.monotonic() - start > 14400:
            raise TimeoutError("Core comparison wait exceeded four hours")
        print("ABLATION WAIT", target, state["stage"], flush=True)
        time.sleep(45)


def main():
    wait_core("calibrated")
    for name in ("normal_pca96", "source_pca96", "source_he96"):
        run("calibrate_models.py", "--method", name, "--workers", "3")
    wait_core("complete")
    for name in ("normal_pca96", "source_pca96", "source_he96"):
        run("evaluate_models.py", "--method", name, "--workers", "3")
    run("evaluate_models.py", "--method", "summary", "--include-rank96")
    run("run_locked_test.py")
    run("verify_inference.py")
    run("build_round_report.py")
    run("verify_round1.py")
    (ROOT / "round1_complete.json").write_text(json.dumps(dict(completed=True, report="index.html",
        scope="Controlled comparison, rank ablation, locked RFMiD holdout and historical lesion benchmark"), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
