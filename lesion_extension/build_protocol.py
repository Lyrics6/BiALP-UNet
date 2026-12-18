"""Build a source-balanced first-round protocol before looking at new scores."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import hashlib
import json

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SEED = 20261213


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v2")
    args = parser.parse_args()
    protocol_path = ROOT / f"protocol_{args.version}.json"
    active_path = ROOT / f"active_manifest_{args.version}.json"
    if protocol_path.exists():
        raise SystemExit("Protocol already exists; preserve it and open a new protocol version for changes")
    old = read(PROJECT / "extension_train_20261212/train_manifest.json")
    old_by_path = {str(Path(r["image_path"]).resolve()): r for r in old["rows"]}
    normal = [dict(r, source_dataset="IDRiD", label=0) for r in old["rows"]
              if r["role"] in {"normal_fit", "normal_calibration"}]
    abnormal = [dict(r, source_dataset="IDRiD", label=1) for r in old["rows"] if r["role"] == "dev_abnormal_local"]
    he_split = read(PROJECT / "basic_v6/runtime/he_v6/split.json")
    he_names = {r["source"] for r in he_split["train"] + he_split["validation"]}
    correspondence = read(PROJECT / "work_inspection/module3_final_delivery_20261207/extension_v1/results/idrid/cross_dataset_correspondence.json")
    # Exclude even weak nearest matches conservatively. A nearest match alone
    # does not prove HE-photo independence for all remaining IDRiD images.
    he_blocked = {Path(r["grading_image"]).stem for r in correspondence
                  if r["segmentation_image"] in he_names and "/a. Training Set/" in r["grading_image"]}
    seg_blocked = {Path(r["grading_image"]).stem for r in correspondence
                   if "/b. Testing Set/" in r["segmentation_image"] and "/a. Training Set/" in r["grading_image"]}
    known = read(ROOT / "data_protocol_worklist.json")["known_same_photo_groups"]
    seg_blocked |= {r["dev_id"].replace("devab_", "") for r in known}
    allowed_abnormal = [r for r in abnormal if Path(r["image_path"]).stem not in he_blocked | seg_blocked]

    rf = PROJECT / "retina_centers/data/external/rfmid"
    download = read(rf / "download_manifest.json")
    rf_rows = []
    for split, filename in (("train", "Training"), ("validation", "Validation"), ("test", "Testing")):
        with (rf / f"labels/RFMiD_{filename}_Labels.csv").open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                key = f"{split}/{r['ID']}"
                path = (rf / download[key]["path"]).resolve()
                labels = [name for name, value in r.items() if name not in {"ID", "Disease_Risk"} and int(value)]
                row = dict(image_id=f"rfmid_{split}_{r['ID']}", image_path=str(path),
                           source_dataset="RFMiD", label=int(r["Disease_Risk"]),
                           sha256=download[key]["sha256"], disease_labels=labels,
                           original_split=split, pure_dr=labels == ["DR"])
                prior = old_by_path.get(str(path))
                if prior:
                    row["pixel_sha256"] = prior["pixel_sha256"]
                    row["geometry_cache"] = prior["prepared_dir"]
                rf_rows.append(row)
    for row in normal + allowed_abnormal:
        row["geometry_cache"] = row["prepared_dir"]
    rng = np.random.default_rng(SEED)

    def shuffled(rows):
        rows = sorted(rows, key=lambda r: r["image_id"])
        return [dict(rows[i]) for i in rng.permutation(len(rows))]

    selected = []

    def allocate(pool, plan):
        pool = shuffled(pool)
        assert len(pool) >= sum(n for role, n in plan), (len(pool), plan)
        start = 0
        for role, count in plan:
            for row in pool[start:start + count]:
                row["role"] = role
                selected.append(row)
            start += count

    allocate(normal, [("normal_fit", 64), ("normal_calibration", 24), ("dev", 32)])
    allocate(allowed_abnormal, [("abnormal_fit", 64), ("dev", 32)])
    allocate([r for r in rf_rows if not r["label"]],
             [("normal_fit", 64), ("normal_calibration", 40), ("dev", 32), ("round_holdout", 32)])
    allocate([r for r in rf_rows if r["pure_dr"]],
             [("abnormal_fit", 48), ("dev", 16), ("round_holdout", 16)])
    allocate([r for r in rf_rows if r["label"] and not r["pure_dr"]],
             [("abnormal_fit", 16), ("dev", 16), ("round_holdout", 16)])
    for row in old["rows"]:
        if row["role"] in {"official_test", "lesion_test"}:
            copy = dict(row, source_dataset="IDRiD", role="historical_" + row["role"])
            selected.append(copy)
    for name in sorted(he_blocked):
        path = PROJECT / "retina_centers/data/idrid/images" / (name + ".jpg")
        selected.append(dict(image_id="HE_anchor_" + name, image_path=str(path),
                             role="frozen_HE_seen_anchor", source_dataset="IDRiD",
                             sha256=digest(path)))

    def signature(row):
        path = Path(row["image_path"])
        assert digest(path) == row["sha256"], str(path)
        with Image.open(path) as im:
            im.draft("RGB", (128, 128))
            thumbnail = np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
        gray = thumbnail.mean(2)
        planes = []
        hashes = []
        for view in (gray, gray[:, ::-1]):
            centered = view.ravel() - view.mean()
            planes.append(centered / max(float(np.linalg.norm(centered)), 1e-8))
            low = dctn(view, norm="ortho")[:8, :8].ravel()[1:]
            bits = low > np.median(low)
            hashes.append(sum(int(v) << i for i, v in enumerate(bits)))
        return thumbnail, planes, hashes

    print("Checking source files and photographic signatures:", len(selected), flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        signatures = list(pool.map(signature, selected))
    parent = list(range(len(selected)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    overlaps = []
    for i, row in enumerate(selected):
        for j in range(i):
            other = selected[j]
            exact = row["sha256"] == other["sha256"] or (row.get("pixel_sha256") and row.get("pixel_sha256") == other.get("pixel_sha256"))
            a, va, ha = signatures[i]
            b, vb, hb = signatures[j]
            near = False
            flipped = False
            if not exact:
                for flip in (0, 1):
                    if (ha[flip] ^ hb[0]).bit_count() > 6:
                        continue
                    cosine = float(va[flip] @ vb[0])
                    color = float(np.abs((a[:, ::-1] if flip else a) - b).mean())
                    if cosine >= .995 and color <= 5.:
                        near, flipped = True, bool(flip)
                        break
            if exact or near:
                parent[find(i)] = find(j)
                overlaps.append(dict(a=row["image_id"], b=other["image_id"], exact=bool(exact), flipped=flipped))
    groups = {}
    for i, row in enumerate(selected):
        groups.setdefault(find(i), []).append(row)
    excluded = []
    retained = []
    for key, rows in groups.items():
        roles = {r["role"] for r in rows}
        if len(roles) > 1:
            priority = [r for r in rows if r["role"].startswith("historical_") or r["role"] in {"round_holdout", "frozen_HE_seen_anchor"}]
            keep = priority[:1]
            excluded += [dict(image_id=r["image_id"], reason="Same-photo cross-role group", roles=sorted(roles)) for r in rows if r not in keep]
        else:
            keep = rows[:1]
            excluded += [dict(image_id=r["image_id"], reason="Same-photo duplicate within role") for r in rows[1:]]
        for r in keep:
            r["photo_group"] = "photo_" + r["sha256"][:20]
            retained.append(r)
    active = [r for r in retained if r["role"] in {"normal_fit", "abnormal_fit", "normal_calibration", "dev"}]
    counts = Counter((r["role"], r["source_dataset"], r.get("label")) for r in active)
    protocol = dict(version="v6_lesion_round1_20261212_" + args.version, seed=SEED,
        scope="First controlled method comparison; developmental benchmark, not a globally unseen clinical blind test",
        basic_version="basic_v6_frozen_20261212",
        basic_manifest_sha256=digest(PROJECT / "basic_v6/frozen_manifest.json"),
        primary_selection_metric="mean of within-source IDRiD and RFMiD image ROC AUC on dev",
        image_score="Mean of top 1% valid continuous anomaly scores, divided by that model's normal-calibration pixel q99.5 scale",
        image_threshold="q95 of the model's normal-calibration image scores; independent of dev labels",
        pixel_threshold="q99.5 of normal-calibration valid pixel scores; no any-pixel image decision",
        comparisons=["normal_PCA", "paper3_shared_noise", "paper4_IRB", "V6_source_PCA_refit", "HE_only", "V6_source_PCA_refit_plus_HE"],
        heldout_policy="round_holdout is excluded from current model selection; historical official/lesion sets are not a new blind test and are not predicted in this stage",
        split_counts=[dict(role=k[0], source=k[1], label=k[2], n=v) for k, v in sorted(counts.items())],
        screening=dict(he_train_or_validation_nearest_IDRiD_excluded=len(he_blocked),
                       lesion_test_nearest_IDRiD_excluded=len(seg_blocked),
                       eligible_IDRiD_abnormal=len(allowed_abnormal),
                       signature_images=len(selected), observed_overlap_pairs=overlaps, exclusions=excluded),
        limitations=["Photo signatures cannot guarantee all differently cropped duplicates are found; patient IDs unavailable",
                     "HE training photograph correspondence is incomplete; remaining IDRiD is developmental evidence, not proven unseen by the full frozen system",
                     "Some materials were used in historical experiments; this round's held-out split does not erase that history",
                     "IDRiD normal means DR0 and DME0 candidates, not confirmation of absence of every eye disease"],
        rows=retained)
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf8")
    active_manifest = dict(scope=protocol["scope"], protocol_version=protocol["version"], protocol_sha256=digest(protocol_path), rows=active)
    active_path.write_text(json.dumps(active_manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(dict(active=len(active), total=len(retained), excluded=len(excluded), counts=protocol["split_counts"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
