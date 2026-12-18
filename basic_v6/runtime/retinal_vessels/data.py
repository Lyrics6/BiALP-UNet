"""Import the supplied datasets without executing bundled code or unsafe extraction."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import io
from pathlib import Path
import tarfile
import zipfile

from .io_utils import save_image, write_json
from PIL import Image
import numpy as np


@dataclass(frozen=True)
class Record:
    dataset: str
    image_id: str
    split: str
    image: Path
    label: Path
    fov: Path | None


VALIDATION_IDS = {"24_training", "28_training", "33_training", "40_training"}


def prepare_drive(archive: str | Path, output: str | Path) -> list[Record]:
    root = Path(output) / "DRIVE"
    allowed = {"images", "1st_manual", "2nd_manual", "mask"}
    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            parts = Path(info.filename.replace("\\", "/")).parts
            if info.is_dir() or info.filename.lower().endswith(".db"):
                continue
            for i, part in enumerate(parts):
                if part in {"training", "test"} and len(parts) == i + 3 and parts[i + 1] in allowed:
                    # The target uses only three validated path components.
                    filename = parts[i + 2]
                    if filename in {".", ".."}:
                        raise ValueError("Invalid archive path")
                    target = root / part / parts[i + 1] / filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read(info))
                    break
    records = drive_records(root)
    if len(records) != 40:
        raise ValueError(f"Expected 40 DRIVE images, found {len(records)} in {root}")
    _write_manifest(Path(output), records, "drive_manifest.json")
    return records


def drive_records(root: str | Path) -> list[Record]:
    root = Path(root)
    records = []
    for folder in ["training", "test"]:
        for image in sorted((root / folder / "images").glob("*.tif")):
            prefix = image.stem.split("_")[0]
            label = root / folder / "1st_manual" / f"{prefix}_manual1.gif"
            fov = root / folder / "mask" / f"{image.stem}_mask.gif"
            if not label.is_file() or not fov.is_file():
                raise FileNotFoundError(f"Missing label/FOV for {image}")
            split = "test" if folder == "test" else ("validation" if image.stem in VALIDATION_IDS else "train")
            records.append(Record("DRIVE", image.stem, split, image, label, fov))
    return records


def prepare_stare(archive: str | Path, output: str | Path) -> list[Record]:
    root = Path(output) / "STARE"
    with zipfile.ZipFile(archive) as source:
        for name in source.namelist():
            if not name.lower().endswith(".tar"):
                continue
            with tarfile.open(fileobj=io.BytesIO(source.read(name)), mode="r:") as tar:
                for member in tar.getmembers():
                    if not member.isfile() or not member.name.lower().endswith(".ppm.gz"):
                        continue
                    filename = Path(member.name).name
                    is_label = ".ah." in filename
                    image_id = filename.split(".")[0]
                    target = root / ("labels" if is_label else "images") / f"{image_id}.png"
                    stream = tar.extractfile(member)
                    if stream is None:
                        raise ValueError(f"Cannot read {member.name}")
                    with Image.open(io.BytesIO(gzip.decompress(stream.read()))) as image:
                        save_image(target, np.asarray(image.convert("L" if is_label else "RGB")))
    records = [Record("STARE", p.stem, "external_test", p, root / "labels" / p.name, None)
               for p in sorted((root / "images").glob("*.png"))]
    if len(records) != 20 or not all(r.label.is_file() for r in records):
        raise ValueError("STARE import must contain 20 paired images and labels")
    _write_manifest(Path(output), records, "stare_manifest.json")
    return records


def prepare_hrf(archive: str | Path, output: str | Path) -> list[Record]:
    root = Path(output) / "HRF"
    with zipfile.ZipFile(archive) as source:
        for name in source.namelist():
            parts = Path(name.replace("\\", "/")).parts
            if name.endswith("/") or Path(name).suffix.lower() not in {".jpg", ".tif"}:
                continue
            category = next((p for p in parts[:-1] if p in {"images", "manual1", "mask"}), None)
            if category:
                target = root / category / parts[-1]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read(name))
    records = []
    for image in sorted((root / "images").glob("*")):
        label = root / "manual1" / f"{image.stem}.tif"
        fov = root / "mask" / f"{image.stem}_mask.tif"
        if label.is_file():
            records.append(Record("HRF", image.stem, "external_test", image, label, fov if fov.is_file() else None))
    if len(records) != 45:
        raise ValueError(f"Expected 45 paired HRF images, found {len(records)}")
    _write_manifest(Path(output), records, "hrf_manifest.json")
    return records


def _write_manifest(root: Path, records: list[Record], filename: str) -> None:
    write_json(root / filename, [{"dataset": r.dataset, "image_id": r.image_id, "split": r.split,
                                "image": r.image.relative_to(root).as_posix(),
                                "label": r.label.relative_to(root).as_posix(),
                                "fov": r.fov.relative_to(root).as_posix() if r.fov else None}
                               for r in records])

