"""Combine development/validation exports without repeating inference."""
import csv
import json
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=['v1','v2','v3','v4','v5'], default='v5')
    args = parser.parse_args()
    suffix = '' if args.version == 'v1' else '_'+args.version
    root = Path(__file__).resolve().parents[1] / "results"
    rows, records, ids = [], [], set()
    for split in ["development", "validation"]:
        folder = split + suffix
        with (root / folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["image_id"] in ids:
                    raise ValueError(f"Duplicate ID: {row['image_id']}")
                ids.add(row["image_id"])
                row["split"] = split
                row["method_version"] = args.version
                if row.get("overlay_path"):
                    row["overlay_path"] = f"{folder}/{row['overlay_path']}"
                rows.append(row)
        for line in (root / folder / "predictions.jsonl").read_text(encoding="utf8").splitlines():
            record = json.loads(line)
            record["split"] = split
            record["method_version"] = args.version
            records.append(record)
    rows.sort(key=lambda r: r["image_id"])
    records.sort(key=lambda r: r["image_id"])
    if [r["image_id"] for r in records] != [r["image_id"] for r in rows]:
        raise ValueError("CSV and JSONL identifiers differ")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (root / f"centers_all_413{suffix}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    with (root / f"centers_all_413{suffix}.jsonl").open("w", encoding="utf8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Merged {len(rows)} samples. Split labels retained; this is not an independent test result.")


if __name__ == "__main__":
    main()
