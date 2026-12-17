"""
audit_images.py

Automated audit of your raw image folder, replacing manual eyeballing:
  1. Dedupe near-identical images (perceptual hash)
  2. Group multi-angle shots of the same product (hash-distance clustering)
  3. Flag blurry / low-quality images (Laplacian variance)
  4. Estimate food vs. non-food split with zero-shot CLIP classification

Output: audit_report.csv (one row per image) + a printed summary.

Usage:
    pip install imagehash pillow opencv-python-headless open_clip_torch torch --break-system-packages
    python audit_images.py --images_dir ./raw_images --out_csv audit_report.csv
"""

import argparse
import csv
from pathlib import Path

import cv2
import imagehash
import torch
from PIL import Image

CANDIDATE_LABELS = [
    "a photo of a food or beverage package",
    "a photo of a cosmetics or personal care product",
    "a photo of a household cleaning product",
    "a photo of an electronics product package",
    "a photo of a stationery item",
]
CATEGORY_MAP = {
    CANDIDATE_LABELS[0]: "food_beverage",
    CANDIDATE_LABELS[1]: "cosmetics_personal_care",
    CANDIDATE_LABELS[2]: "household_cleaning",
    CANDIDATE_LABELS[3]: "electronics",
    CANDIDATE_LABELS[4]: "stationery",
}


def blur_score(image_path):
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return cv2.Laplacian(img, cv2.CV_64F).var()


def compute_phash(image_path):
    with Image.open(image_path) as im:
        return imagehash.phash(im.convert("RGB"))


def group_by_similarity(hashes, max_distance=8):
    """Union-find style grouping: images within max_distance hash
    distance are treated as multiple angles of the same product."""
    items = list(hashes.items())
    parent = {name: name for name, _ in items}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            name_i, hash_i = items[i]
            name_j, hash_j = items[j]
            if hash_i - hash_j <= max_distance:
                union(name_i, name_j)

    groups = {}
    for name, _ in items:
        root = find(name)
        groups.setdefault(root, []).append(name)
    # relabel roots as group_0001, group_0002, ...
    relabeled = {}
    for i, members in enumerate(groups.values(), start=1):
        gid = f"group_{i:04d}"
        for m in members:
            relabeled[m] = gid
    return relabeled


def classify_categories(image_paths):
    """Zero-shot food vs non-food (and finer category) using CLIP.
    No training or manual labels required."""
    import open_clip

    # "-quickgelu" variant matches the activation function the OpenAI
    # weights were actually trained with; without it, predictions are
    # computed with a mismatched architecture (see the warning you saw).
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai"
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    model.eval()

    text_tokens = tokenizer(CANDIDATE_LABELS)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    results = {}
    with torch.no_grad():
        for p in image_paths:
            try:
                image = preprocess(Image.open(p).convert("RGB")).unsqueeze(0)
            except Exception:
                results[p.name] = "unknown"
                continue
            image_features = model.encode_image(image)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            sims = (image_features @ text_features.T).squeeze(0)
            best_idx = sims.argmax().item()
            results[p.name] = CATEGORY_MAP[CANDIDATE_LABELS[best_idx]]
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_csv", default="audit_report.csv")
    ap.add_argument("--blur_threshold", type=float, default=20.0,
                     help="Below this Laplacian variance, flag as low quality (default: 20.0)")
    ap.add_argument("--dup_hash_distance", type=int, default=3,
                     help="Hash distance at/below which images are exact-ish duplicates")
    ap.add_argument("--group_hash_distance", type=int, default=8,
                     help="Hash distance at/below which images are same-product angles")
    ap.add_argument("--skip_clip", action="store_true",
                     help="Skip category classification (faster, no torch/open_clip needed)")
    args = ap.parse_args()

    images_dir = Path(args.images_dir)
    exts = {".jpg", ".jpeg", ".png"}
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)
    print(f"found {len(image_paths)} images")

    # 1. hashes + blur scores
    hashes, blurs = {}, {}
    for p in image_paths:
        hashes[p.name] = compute_phash(p)
        blurs[p.name] = blur_score(p)

    # 2. exact-ish duplicate detection (very tight threshold)
    dup_groups = group_by_similarity(hashes, max_distance=args.dup_hash_distance)
    seen_dup_roots = set()
    is_duplicate = {}
    for name, gid in dup_groups.items():
        is_duplicate[name] = gid in seen_dup_roots
        seen_dup_roots.add(gid)

    # 3. same-product-multi-angle grouping (looser threshold)
    product_groups = group_by_similarity(hashes, max_distance=args.group_hash_distance)

    # 4. category classification
    if args.skip_clip:
        categories = {p.name: "not_classified" for p in image_paths}
    else:
        print("running zero-shot category classification (CLIP)...")
        categories = classify_categories(image_paths)

    # write report
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "product_group", "is_likely_duplicate",
                          "blur_score", "low_quality", "predicted_category"])
        for p in image_paths:
            name = p.name
            writer.writerow([
                name, product_groups[name], is_duplicate.get(name, False),
                round(blurs[name], 1), blurs[name] < args.blur_threshold,
                categories[name],
            ])

    # summary
    n_total = len(image_paths)
    n_dupes = sum(is_duplicate.values())
    n_groups = len(set(product_groups.values()))
    n_low_quality = sum(1 for v in blurs.values() if v < args.blur_threshold)
    cat_counts = {}
    for c in categories.values():
        cat_counts[c] = cat_counts.get(c, 0) + 1

    import statistics
    blur_values = sorted(blurs.values())
    def pct(p):
        idx = min(len(blur_values) - 1, int(p / 100 * len(blur_values)))
        return blur_values[idx]

    print("\n=== AUDIT SUMMARY ===")
    print(f"total images:            {n_total}")
    print(f"likely exact duplicates: {n_dupes}")
    print(f"distinct product groups: {n_groups}  (avg {n_total/max(n_groups,1):.1f} images/product)")
    print(f"low quality (blurry, threshold={args.blur_threshold}): {n_low_quality}")
    print("blur score distribution (higher = sharper):")
    print(f"  min={blur_values[0]:.1f}  p10={pct(10):.1f}  p25={pct(25):.1f}  "
          f"median={pct(50):.1f}  p75={pct(75):.1f}  p90={pct(90):.1f}  max={blur_values[-1]:.1f}")
    print("  -> pick --blur_threshold near your p10-p20 to flag only the genuinely worst images")
    print("category breakdown:")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"  {cat:28s} {count:4d}  ({100*count/n_total:.0f}%)")
    print(f"\nfull per-image report written to {args.out_csv}")


if __name__ == "__main__":
    main()