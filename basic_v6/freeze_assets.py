"""Snapshot the user-selected V6 baseline without modifying historical assets."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
V6 = Path(r"D:\Temp\pkg_analysis_20261212\v6\retina_v6_hemorrhage")
OLD = PROJECT / "extension_restart_20261211"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if (ROOT / "frozen_manifest.json").exists():
        raise SystemExit("Already frozen: use upstream_adapter.py --verify; do not overwrite this version.")
    sources = []
    old_manifest = json.loads((OLD / "upstream_manifest.json").read_text(encoding="utf8"))
    for entry in old_manifest["files"]:
        path = Path(entry["path"])
        if path.parts[:2] == ("upstream", "centers"):
            sources.append((OLD / path, Path("centers") / Path(*path.parts[2:]), entry["sha256"]))
    for name in ("preprocess.py", "reference/config.json", "reference/reference.png", "reference/reference_mask.png"):
        source = OLD / "upstream" / name
        sources.append((source, Path(name), sha(source)))
    for name in ("team_api_v6.py", "retina_v5.py", "pca_extension.py", "hemorrhage_v6.py", "lesion_guard.py"):
        source = V6 / name
        sources.append((source, Path("runtime") / name, sha(source)))
    for source in sorted((V6 / "retinal_vessels").rglob("*.py")):
        if "__pycache__" not in source.parts:
            sources.append((source, Path("runtime/retinal_vessels") / source.relative_to(V6 / "retinal_vessels"), sha(source)))
    for name in ("models/vessel_ensemble.joblib", "he_v6/hemorrhage_discriminator.joblib", "he_v6/config.json", "he_v6/split.json", "he_v6/training.json"):
        source = V6 / name
        sources.append((source, Path("runtime") / name, sha(source)))
    records = []
    for source, relative, expected in sources:
        assert source.is_file() and sha(source) == expected, str(source)
        dest = ROOT / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            assert sha(dest) == expected, f"Refusing to overwrite different asset: {dest}"
        else:
            shutil.copy2(source, dest)
        assert sha(dest) == expected
        records.append(dict(path=relative.as_posix(), sha256=expected, bytes=dest.stat().st_size,
                            source=str(source)))
    for name in ("upstream_adapter.py", "verify_v6.py", "freeze_assets.py"):
        path = ROOT / name
        records.append(dict(path=name, sha256=sha(path), bytes=path.stat().st_size,
                            source="Current project integration; original V6 algorithms retained"))
    manifest = dict(version="basic_v6_frozen_20261212", selected_by="Explicit user instruction on 2026-12-12",
                    scope="Tasks 1-5 only; fixed centers, alignment, color, V6 HE-protected vessels and inpainting",
                    he_mode="canonical_plus_native1280", pca_inference_in_basic=False,
                    he_supervision_disclosure="The fixed V6 protection model was trained with HE pixel labels; training provenance is retained",
                    files=records)
    (ROOT / "frozen_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(dict(files=len(records), bytes=sum(r["bytes"] for r in records)), ensure_ascii=False))


if __name__ == "__main__":
    main()
