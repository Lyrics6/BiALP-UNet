"""Finish pending lesion evaluation, report and artifact checks, without refit."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    print("FINALIZE", script, *args, flush=True)
    subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, check=True)


def main():
    run("evaluate_lesions.py", "--workers", "3")
    run("verify_inference.py")
    run("build_round_report.py")
    run("verify_round1.py")
    (ROOT / "round1_complete.json").write_text(json.dumps(dict(completed=True, verified=True,
        report="index.html", scope="Controlled comparison, rank/spatial ablations, locked RFMiD holdout, historical lesion benchmark"), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
