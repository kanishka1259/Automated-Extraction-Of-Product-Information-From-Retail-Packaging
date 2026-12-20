"""
split_dataset.py  -  Leakage-Free Brand/FSSAI-Disjoint Dataset Splitter
========================================================================
Creates reproducible train / val / test_holdout splits from your clean
packaging dataset while preventing brand/SKU leakage across splits.

Images are grouped into brand/product clusters using strong identity signals:
  1. Same product_group_id (from audit_report.csv)
  2. Same 14-digit FSSAI license number
  3. Same barcode (EAN/UPC)
  4. Same corporate consumer-care email domain (excluding gmail/yahoo/etc.)
  5. Same consumer-care phone number

Whole clusters are assigned to train / val / test_holdout so that no brand
or manufacturer license appears in both training and held-out test sets.

Outputs (in --out_dir, default `splits/`):
  - manifest.csv                    (per-image split, cluster_id, category)
  - train.txt / val.txt / test_holdout.txt
  - train.jsonl / val.jsonl / test_holdout.jsonl
  - test_holdout_ground_truth.json  (ready for human review & benchmark.py)
  - split_summary.json              (counts, category balance, leakage check)

Usage:
    python split_dataset.py
    python split_dataset.py --test_ratio 0.15 --val_ratio 0.10 --seed 42
    python split_dataset.py --blank_gt   # leave ground-truth fields empty
"""

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

# Windows UTF-8 console fix
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

ALL_FIELDS = [
    "barcode",
    "category",
    "brand",
    "product_name",
    "mrp",
    "net_quantity",
    "mfg_date",
    "expiry_or_best_before",
    "batch_number",
    "manufacturer_packer_importer",
    "consumer_care",
    "fssai_number",
    "ingredients",
    "allergens",
    "nutrition_facts",
    "warnings_safety",
    "warranty",
]

GENERIC_EMAIL_DOMAINS = {
    "gmail.com",
    "yahoo.com",
    "yahoo.co.in",
    "hotmail.com",
    "outlook.com",
    "rediffmail.com",
    "live.com",
    "icloud.com",
    "protonmail.com",
}


# ---------------------------------------------------------------------------
# Signal extraction
# ---------------------------------------------------------------------------

def extract_identity_keys(rec: Dict, audit_row: Dict) -> List[Tuple[str, str]]:
    """Return list of (signal_type, canonical_value) keys linking related products."""
    keys: List[Tuple[str, str]] = []

    gid = (audit_row.get("product_group_id") or "").strip()
    if gid and gid != "unknown":
        keys.append(("group", gid))

    fssai = re.sub(r"\D", "", str(rec.get("fssai_number", "") or ""))
    if len(fssai) == 14:
        keys.append(("fssai", fssai))

    bc = re.sub(r"\D", "", str(rec.get("barcode", "") or ""))
    if len(bc) in (8, 12, 13):
        keys.append(("barcode", bc))

    care = str(rec.get("consumer_care", "") or "")
    for m in re.finditer(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})", care):
        dom = m.group(1).lower().strip(".")
        if dom and dom not in GENERIC_EMAIL_DOMAINS:
            keys.append(("email_domain", dom))

    for m in re.finditer(r"Phone:\s*([+\d\- ]{8,})", care):
        digits = re.sub(r"\D", "", m.group(1))
        if len(digits) >= 8:
            keys.append(("phone", digits[-10:]))

    return keys


# ---------------------------------------------------------------------------
# Union-Find clustering
# ---------------------------------------------------------------------------

def build_brand_clusters(
    filenames: List[str],
    results_by_file: Dict[str, Dict],
    audit_by_file: Dict[str, Dict],
) -> Tuple[Dict[str, List[str]], Dict[str, List[Tuple[str, str]]]]:
    parent = {fn: fn for fn in filenames}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    signal_to_files: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    file_signals: Dict[str, List[Tuple[str, str]]] = {}

    for fn in filenames:
        keys = extract_identity_keys(results_by_file.get(fn, {}), audit_by_file.get(fn, {}))
        file_signals[fn] = keys
        for k in keys:
            signal_to_files[k].append(fn)

    for key, members in signal_to_files.items():
        if len(members) > 1:
            first = members[0]
            for other in members[1:]:
                union(first, other)

    raw_clusters: Dict[str, List[str]] = defaultdict(list)
    for fn in filenames:
        raw_clusters[find(fn)].append(fn)

    # Sort clusters deterministically by (-size, first_filename)
    ordered = sorted(raw_clusters.values(), key=lambda m: (-len(m), sorted(m)[0]))
    clusters = {f"brand_cluster_{i:04d}": sorted(members) for i, members in enumerate(ordered, start=1)}
    return clusters, file_signals


# ---------------------------------------------------------------------------
# Group-aware split assignment
# ---------------------------------------------------------------------------

def assign_splits(
    clusters: Dict[str, List[str]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
) -> Dict[str, str]:
    """
    Assign whole clusters to train / val / test_holdout so that:
      - No cluster is ever split across partitions.
      - Very large clusters (> 40% of test target) go to train to keep
        test_holdout diverse across many distinct brands.
      - Split sizes stay close to target ratios.
    """
    total = sum(len(m) for m in clusters.values())
    targets = {
        "train": total * train_ratio,
        "val": total * val_ratio,
        "test_holdout": total * test_ratio,
    }
    counts = {"train": 0, "val": 0, "test_holdout": 0}
    max_eval_cluster = max(3, int(targets["test_holdout"] * 0.25))

    rng = random.Random(seed)
    cluster_items = list(clusters.items())
    # Shuffle within same-size groups, process larger clusters first for tight packing
    rng.shuffle(cluster_items)
    cluster_items.sort(key=lambda kv: -len(kv[1]))

    cluster_to_split: Dict[str, str] = {}
    for cid, members in cluster_items:
        sz = len(members)
        if sz > max_eval_cluster:
            chosen = "train"
        else:
            # Pick split with highest remaining fractional deficit
            chosen = max(
                ("train", "val", "test_holdout"),
                key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0),
            )
        cluster_to_split[cid] = chosen
        counts[chosen] += sz

    return cluster_to_split


# ---------------------------------------------------------------------------
# Leakage audit
# ---------------------------------------------------------------------------

def verify_no_leakage(
    file_to_split: Dict[str, str],
    file_signals: Dict[str, List[Tuple[str, str]]],
) -> Dict[str, int]:
    signal_splits: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for fn, sp in file_to_split.items():
        for sig in file_signals.get(fn, []):
            signal_splits[sig].add(sp)

    leaks = Counter()
    for (sig_type, _), sps in signal_splits.items():
        if len(sps) > 1:
            leaks[sig_type] += 1
    return dict(leaks)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Create leakage-free train / val / test_holdout splits")
    ap.add_argument("--audit_csv", default="audit_report.csv", help="Path to audit_report.csv")
    ap.add_argument("--results_jsonl", default="results.jsonl", help="Path to results.jsonl")
    ap.add_argument("--out_dir", default="splits", help="Output directory for split artifacts")
    ap.add_argument("--train_ratio", type=float, default=0.75, help="Train fraction (default: 0.75)")
    ap.add_argument("--val_ratio", type=float, default=0.12, help="Validation fraction (default: 0.12)")
    ap.add_argument("--test_ratio", type=float, default=0.13, help="Held-out test fraction (default: 0.13)")
    ap.add_argument("--include_blurry", action="store_true", help="Include blurry images")
    ap.add_argument("--include_duplicates", action="store_true", help="Include duplicate images")
    ap.add_argument("--blank_gt", action="store_true", help="Leave test_holdout_ground_truth.json fields blank instead of pre-filling drafts")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = ap.parse_args()

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-3:
        ap.error(f"Ratios must sum to 1.0 (got {ratio_sum:.3f})")

    # 1. Load audit_report.csv
    audit_by_file: Dict[str, Dict] = {}
    if not os.path.exists(args.audit_csv):
        raise FileNotFoundError(f"Missing {args.audit_csv}. Run audit_pipeline.py first.")

    with open(args.audit_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fn = row["filename"].strip()
            is_blurry = row.get("is_blurry", row.get("low_quality", "False")).lower() == "true"
            is_dup = row.get("is_duplicate", row.get("is_likely_duplicate", "False")).lower() == "true"
            if not args.include_blurry and is_blurry:
                continue
            if not args.include_duplicates and is_dup:
                continue
            audit_by_file[fn] = row

    # 2. Load results.jsonl (if present)
    results_by_file: Dict[str, Dict] = {}
    if os.path.exists(args.results_jsonl):
        with open(args.results_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    fn = Path(str(rec.get("filename", ""))).name
                    if fn:
                        results_by_file[fn] = rec

    filenames = sorted(audit_by_file.keys())
    if not filenames:
        raise ValueError("No eligible images found after filtering.")

    # 3. Cluster by brand/manufacturer signals
    clusters, file_signals = build_brand_clusters(filenames, results_by_file, audit_by_file)
    cluster_to_split = assign_splits(
        clusters, args.train_ratio, args.val_ratio, args.test_ratio, seed=args.seed
    )

    file_to_cluster: Dict[str, str] = {}
    file_to_split: Dict[str, str] = {}
    for cid, members in clusters.items():
        sp = cluster_to_split[cid]
        for fn in members:
            file_to_cluster[fn] = cid
            file_to_split[fn] = sp

    # 4. Verify zero cross-split leakage
    leaks = verify_no_leakage(file_to_split, file_signals)

    # 5. Write outputs
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Manifest CSV
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "split", "cluster_id", "category", "fssai_number", "barcode", "signals"])
        for fn in filenames:
            rec = results_by_file.get(fn, {})
            arow = audit_by_file.get(fn, {})
            sigs = ";".join(f"{t}:{v}" for t, v in file_signals.get(fn, []) if t != "group")
            writer.writerow([
                fn,
                file_to_split[fn],
                file_to_cluster[fn],
                arow.get("category", rec.get("category", "")),
                rec.get("fssai_number", ""),
                rec.get("barcode", ""),
                sigs,
            ])

    # Per-split .txt and .jsonl
    split_files: Dict[str, List[str]] = defaultdict(list)
    for fn in filenames:
        split_files[file_to_split[fn]].append(fn)

    for sp in ("train", "val", "test_holdout"):
        fns = sorted(split_files[sp])
        with open(out_dir / f"{sp}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(fns) + ("\n" if fns else ""))
        with open(out_dir / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for fn in fns:
                rec = results_by_file.get(fn, {"filename": fn})
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Scaffold test_holdout_ground_truth.json (compatible with benchmark.py)
    gt_records = []
    for fn in sorted(split_files["test_holdout"]):
        rec = results_by_file.get(fn, {})
        arow = audit_by_file.get(fn, {})
        if args.blank_gt:
            fields = {k: "" for k in ALL_FIELDS}
            fields["category"] = arow.get("category", "")
        else:
            fields = {k: str(rec.get(k, "") or "") for k in ALL_FIELDS}
            if not fields["category"]:
                fields["category"] = arow.get("category", "")
        gt_records.append({
            "filename": fn,
            "verified": False,
            "fields": fields,
        })

    gt_path = out_dir / "test_holdout_ground_truth.json"
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump({"records": gt_records}, f, indent=2, ensure_ascii=False)

    # Summary JSON
    multi_clusters = [c for c in clusters.values() if len(c) > 1]
    cat_by_split = {}
    for sp in ("train", "val", "test_holdout"):
        cat_by_split[sp] = dict(Counter(audit_by_file[fn].get("category", "unknown") for fn in split_files[sp]))

    summary = {
        "total_clean_images": len(filenames),
        "total_brand_clusters": len(clusters),
        "multi_image_clusters": len(multi_clusters),
        "largest_cluster_size": max(len(c) for c in clusters.values()),
        "split_counts": {sp: len(split_files[sp]) for sp in ("train", "val", "test_holdout")},
        "split_cluster_counts": {
            sp: len({file_to_cluster[fn] for fn in split_files[sp]})
            for sp in ("train", "val", "test_holdout")
        },
        "category_distribution": cat_by_split,
        "cross_split_leakage": leaks,
    }

    with open(out_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Print console report
    print("\n============================================================")
    print("       BRAND / FSSAI-DISJOINT DATASET SPLIT SUMMARY         ")
    print("============================================================")
    print(f"Total clean images:     {summary['total_clean_images']}")
    print(f"Distinct brand clusters:{summary['total_brand_clusters']}  (multi-image: {summary['multi_image_clusters']}, max size: {summary['largest_cluster_size']})")
    print("\nSplit Breakdown:")
    for sp in ("train", "val", "test_holdout"):
        n = summary["split_counts"][sp]
        nc = summary["split_cluster_counts"][sp]
        pct = 100.0 * n / len(filenames)
        print(f"  {sp:<14}: {n:4d} images ({pct:5.1f}%)  | {nc:4d} distinct clusters")
    print(f"\nCross-split leakage check: {'PASS (0 leaks)' if not leaks else f'WARNING: {leaks}'}")
    print(f"\nFiles written to '{out_dir}/':")
    print(f"  - manifest.csv, split_summary.json")
    print(f"  - train.txt / val.txt / test_holdout.txt")
    print(f"  - train.jsonl / val.jsonl / test_holdout.jsonl")
    print(f"  - test_holdout_ground_truth.json  ({len(gt_records)} images ready for review)")


if __name__ == "__main__":
    main()
