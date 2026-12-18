"""Extract only the IDRiD center-localization data from the supplied archive."""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import zipfile
from pathlib import Path


def read_centers(raw: bytes) -> dict[str, tuple[float, float]]:
    result = {}
    for row in csv.reader(io.StringIO(raw.decode("utf-8-sig"))):
        if not row or not row[0].strip() or row[0].strip().lower() == "image no":
            continue
        name = row[0].strip()
        if name in result:
            raise ValueError(f"Duplicate annotation: {name}")
        result[name] = (float(row[1]), float(row[2]))
    return result


def prepare(archive: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    images_dir = output / "images"
    images_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        od = read_centers(z.read("IDRiD_OD_Center_Training_set.csv"))
        fovea = read_centers(z.read("IDRiD_Fovea_Center_Training_set.csv"))
        # Training c contains segmentation images named IDRiD_01, not IDRiD_001.
        members = {Path(n).stem: n for n in z.namelist()
                   if "/Training a and b/" in n and Path(n).suffix.lower() == ".jpg"}
        if set(members) != set(od) or set(members) != set(fovea):
            raise ValueError("Image/OD/fovea identifiers do not match exactly")
        names = sorted(members)
        shuffled = names.copy()
        random.Random(2026).shuffle(shuffled)
        development = set(shuffled[:round(len(names) * .2)])
        with (output / "annotations.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", "image_path", "od_x", "od_y", "fovea_x", "fovea_y", "split"])
            for name in names:
                dst = images_dir / f"{name}.jpg"
                if not dst.exists():
                    # Flatten names instead of trusting paths in the zip.
                    dst.write_bytes(z.read(members[name]))
                writer.writerow([name, f"images/{dst.name}", *od[name], *fovea[name],
                                 "development" if name in development else "validation"])
    info = {"source_archive": archive.name, "images": len(names),
            "development": len(development), "validation": len(names) - len(development),
            "split_seed": 2026, "annotation_coordinates": "original CSV x,y; no offset applied",
            "note": "The supplied archive calls all 413 images training. The split here is local, not an official IDRiD test split."}
    (output / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/idrid"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.output), ensure_ascii=False, indent=2))
