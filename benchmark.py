"""
benchmark.py  -  Field-by-Field Packaging Extraction Benchmark
==============================================================
Evaluates and compares one or more extraction models (e.g., Rules-only,
Hybrid Rules+VLM, Fine-tuned VLM) against a curated ground-truth JSON
on unseen retail packaging images.

Metrics computed per field:
  - Exact Match (normalized string equality)
  - Levenshtein Similarity (0.0 - 1.0, for free-text fields)
  - Numeric / Canonical Match (for MRP, Net Quantity with unit conversion,
    and Mfg/Expiry dates in Indian packaging formats)
  - Field Recall, Precision, F1, and Hallucination Rate (false positives on empty GT)

Supports:
  - Per-image evaluation (matching on `filename`)
  - Multi-angle product evaluation (fusing predictions across `images` per `product_id`)
  - Ground-truth scaffolding from a folder of new product photos (`--init_template`)
  - Input prediction formats: .jsonl, .json, .csv (directly compatible with extract.py)

Usage:
  1. Scaffold ground-truth template from your unseen product photos:
     python benchmark.py --init_template --images_dir unseen_test/images --out unseen_test/ground_truth.json

  2. Evaluate and compare models side-by-side:
     python benchmark.py \\
       --ground_truth unseen_test/ground_truth.json \\
       --pred rules=unseen_test/preds_rules.jsonl \\
       --pred hybrid_vlm=unseen_test/preds_vlm.jsonl \\
       --pred finetuned=unseen_test/preds_ft.jsonl \\
       --out_csv unseen_test/benchmark_summary.csv \\
       --out_json unseen_test/benchmark_report.json \\
       --show_errors
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Windows UTF-8 console fix
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Field taxonomy
# ---------------------------------------------------------------------------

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

# Primary scoring metric per field type
FIELD_TYPE = {
    "barcode": "exact",
    "fssai_number": "exact",
    "category": "exact",
    "batch_number": "exact",
    "mrp": "mrp",
    "net_quantity": "net_qty",
    "mfg_date": "date",
    "expiry_or_best_before": "date",
    "brand": "text",
    "product_name": "text",
    "manufacturer_packer_importer": "text",
    "consumer_care": "text",
    "ingredients": "text",
    "allergens": "text",
    "nutrition_facts": "text",
    "warnings_safety": "text",
    "warranty": "text",
}

KEY_COMPLIANCE_FIELDS = [
    "barcode",
    "brand",
    "product_name",
    "mrp",
    "net_quantity",
    "mfg_date",
    "expiry_or_best_before",
    "fssai_number",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Normalization & distance utilities
# ---------------------------------------------------------------------------

def normalize_text(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_id(s: str) -> str:
    if not s:
        return ""
    return re.sub(r"[\s\-_]", "", str(s).strip().lower())


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def levenshtein_similarity(a: str, b: str) -> float:
    na, nb = normalize_text(a), normalize_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    max_len = max(len(na), len(nb))
    return 1.0 - (levenshtein_distance(na, nb) / max_len)


def parse_mrp(s: str) -> Optional[float]:
    if not s:
        return None
    cleaned = str(s).replace(",", "")
    m = re.search(r"(\d+(?:\.\d{1,2})?)", cleaned)
    return float(m.group(1)) if m else None


_UNIT_SCALE = {
    "kg": ("g", 1000.0),
    "kgs": ("g", 1000.0),
    "g": ("g", 1.0),
    "gm": ("g", 1.0),
    "gms": ("g", 1.0),
    "gram": ("g", 1.0),
    "grams": ("g", 1.0),
    "mg": ("g", 0.001),
    "l": ("ml", 1000.0),
    "ltr": ("ml", 1000.0),
    "litre": ("ml", 1000.0),
    "litres": ("ml", 1000.0),
    "liter": ("ml", 1000.0),
    "liters": ("ml", 1000.0),
    "ml": ("ml", 1.0),
    "pcs": ("pcs", 1.0),
    "pc": ("pcs", 1.0),
    "piece": ("pcs", 1.0),
    "pieces": ("pcs", 1.0),
    "unit": ("pcs", 1.0),
    "units": ("pcs", 1.0),
    "n": ("pcs", 1.0),
}


def parse_net_qty(s: str) -> Optional[Tuple[float, str]]:
    if not s:
        return None
    m = re.search(
        r"(\d+(?:\.\d+)?)\s*(kg|kgs|gms|gm|grams|gram|mg|g|ltr|litres|litre|liters|liter|ml|l|pieces|piece|pcs|pc|units|unit|n)\b",
        str(s).lower(),
    )
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    canon_unit, factor = _UNIT_SCALE.get(unit, (unit, 1.0))
    return (round(val * factor, 4), canon_unit)


_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _norm_year(y: int) -> int:
    return y + 2000 if y < 100 else y


def parse_date_or_duration(s: str) -> Optional[Tuple]:
    """
    Canonicalize Indian packaging dates and shelf-life phrases:
      - DD/MM/YYYY or DD-MM-YY  -> ("ymd", year, month, day)
      - MM/YYYY or MM/YY        -> ("ym", year, month)
      - Mon YYYY / Month 'YY    -> ("ym", year, month)
      - "6 months from mfg"     -> ("dur", 6, "months")
    """
    if not s:
        return None
    t = normalize_text(s)

    # Duration (e.g. "6 months", "12 months from mfg", "180 days")
    m_dur = re.search(r"(\d+)\s*(day|days|week|weeks|month|months|year|years)\b", t)
    if m_dur:
        num = int(m_dur.group(1))
        unit = m_dur.group(2).rstrip("s") + "s"
        return ("dur", num, unit)

    # DD/MM/YYYY or DD.MM.YY or DD-MM-YYYY
    m_dmy = re.search(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})\b", t)
    if m_dmy:
        d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), _norm_year(int(m_dmy.group(3)))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return ("ymd", y, mo, d)

    # DD Mon YYYY (e.g., "15 Jan 2026")
    m_dmony = re.search(r"\b(\d{1,2})\s+([a-z]{3,9})\s*['\-]?\s*(\d{2,4})\b", t)
    if m_dmony and m_dmony.group(2) in _MONTHS:
        d = int(m_dmony.group(1))
        mo = _MONTHS[m_dmony.group(2)]
        y = _norm_year(int(m_dmony.group(3)))
        return ("ymd", y, mo, d)

    # Mon YYYY or Month 'YY (e.g., "July 2024", "Oct'25")
    m_mony = re.search(r"\b([a-z]{3,9})\s*['\-/\s]\s*(\d{2,4})\b", t)
    if m_mony and m_mony.group(1) in _MONTHS:
        mo = _MONTHS[m_mony.group(1)]
        y = _norm_year(int(m_mony.group(2)))
        return ("ym", y, mo)

    # MM/YYYY or MM/YY
    m_my = re.search(r"\b(\d{1,2})[/.\-](\d{2,4})\b", t)
    if m_my:
        mo, y = int(m_my.group(1)), _norm_year(int(m_my.group(2)))
        if 1 <= mo <= 12:
            return ("ym", y, mo)

    return None


# ---------------------------------------------------------------------------
# Field-level scoring
# ---------------------------------------------------------------------------

def score_field(field: str, gt_val: str, pred_val: str, text_threshold: float = 0.80) -> Dict:
    """
    Score a single (ground_truth, prediction) pair for a given field.
    Returns dict with exact_match, numeric_match, lev_sim, and primary_match.
    """
    gt_s = str(gt_val or "").strip()
    pr_s = str(pred_val or "").strip()
    ftype = FIELD_TYPE.get(field, "text")

    exact = normalize_text(gt_s) == normalize_text(pr_s)
    if ftype == "exact" and field in ("barcode", "fssai_number", "batch_number"):
        exact = normalize_id(gt_s) == normalize_id(pr_s)

    lev_sim = levenshtein_similarity(gt_s, pr_s)
    num_match = None

    if ftype == "mrp":
        g_num, p_num = parse_mrp(gt_s), parse_mrp(pr_s)
        num_match = (g_num is not None and p_num is not None and abs(g_num - p_num) <= 0.01)
        primary = bool(num_match or exact)
    elif ftype == "net_qty":
        g_q, p_q = parse_net_qty(gt_s), parse_net_qty(pr_s)
        num_match = (
            g_q is not None
            and p_q is not None
            and g_q[1] == p_q[1]
            and abs(g_q[0] - p_q[0]) <= 0.01
        )
        primary = bool(num_match or exact)
    elif ftype == "date":
        g_d, p_d = parse_date_or_duration(gt_s), parse_date_or_duration(pr_s)
        num_match = (g_d is not None and p_d is not None and g_d == p_d)
        primary = bool(num_match or exact)
    elif ftype == "exact":
        primary = exact
    else:
        primary = exact or (lev_sim >= text_threshold)

    return {
        "exact_match": exact,
        "numeric_match": num_match,
        "lev_sim": lev_sim,
        "primary_match": primary,
    }


# ---------------------------------------------------------------------------
# Data loading & multi-angle fusion
# ---------------------------------------------------------------------------

def load_predictions(path: str) -> Dict[str, Dict]:
    """Load predictions from .jsonl, .json, or .csv keyed by filename."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    records = []
    if p.suffix.lower() == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    elif p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
            records = data if isinstance(data, list) else list(data.values())
    elif p.suffix.lower() == ".csv":
        with open(p, "r", encoding="utf-8") as f:
            records = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported prediction format: {p.suffix}")

    by_filename = {}
    for rec in records:
        fn = Path(str(rec.get("filename", ""))).name
        if fn:
            by_filename[fn] = rec
    return by_filename


def fuse_multi_angle(angle_records: List[Dict]) -> Dict:
    """
    Merge predictions from multiple photos of the same physical product
    (e.g., front, back, batch/date stamp) into one unified record.
    """
    fused = {k: "" for k in ALL_FIELDS}
    for rec in angle_records:
        if not rec:
            continue
        for field in ALL_FIELDS:
            val = str(rec.get(field, "") or "").strip()
            if not val:
                continue
            cur = fused[field]
            if not cur:
                fused[field] = val
            elif field in ("ingredients", "nutrition_facts", "manufacturer_packer_importer", "consumer_care"):
                if len(val) > len(cur):
                    fused[field] = val
            elif field == "fssai_number" and len(re.sub(r"\D", "", val)) == 14:
                fused[field] = val
    return fused


def load_ground_truth(path: str) -> List[Dict]:
    """
    Load ground truth from JSON.
    Supports:
      1. List of per-image dicts: [{"filename": "img1.jpg", "brand": "...", ...}]
      2. List of multi-angle product dicts: [{"product_id": "prod01", "images": [...], "fields": {...}}]
      3. export_corrections_to_paddle.py output: [{"image": "...", "fields": {...}}]
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict) and "products" in raw:
        raw = raw["products"]
    elif isinstance(raw, dict) and "records" in raw:
        raw = raw["records"]

    normalized = []
    for idx, item in enumerate(raw):
        fields = item.get("fields", item)
        if "images" in item and isinstance(item["images"], list):
            images = [Path(x).name for x in item["images"]]
            pid = item.get("product_id", f"product_{idx + 1:02d}")
            normalized.append({"id": pid, "images": images, "fields": fields})
        else:
            fn = Path(str(item.get("filename") or item.get("image") or "")).name
            if not fn:
                continue
            normalized.append({"id": fn, "images": [fn], "fields": fields})
    return normalized


# ---------------------------------------------------------------------------
# Evaluation engine
# ---------------------------------------------------------------------------

def evaluate_model(
    gt_items: List[Dict],
    preds_by_file: Dict[str, Dict],
    text_threshold: float = 0.80,
) -> Dict:
    per_field = {}
    errors = []

    for field in ALL_FIELDS:
        gt_non_empty = 0
        pred_non_empty = 0
        exact_hits = 0
        primary_hits = 0
        numeric_hits = 0
        numeric_total = 0
        hallucinations = 0
        lev_scores = []

        for item in gt_items:
            gt_val = str(item["fields"].get(field, "") or "").strip()
            angle_preds = [preds_by_file.get(fn) for fn in item["images"] if fn in preds_by_file]
            pred_rec = fuse_multi_angle(angle_preds) if len(item["images"]) > 1 else (angle_preds[0] if angle_preds else {})
            pred_val = str(pred_rec.get(field, "") or "").strip()

            if gt_val:
                gt_non_empty += 1
                sc = score_field(field, gt_val, pred_val, text_threshold=text_threshold)
                if sc["exact_match"]:
                    exact_hits += 1
                if sc["primary_match"]:
                    primary_hits += 1
                else:
                    errors.append({
                        "item_id": item["id"],
                        "field": field,
                        "gt": gt_val,
                        "pred": pred_val,
                        "lev_sim": round(sc["lev_sim"], 3),
                    })
                if sc["numeric_match"] is not None:
                    numeric_total += 1
                    if sc["numeric_match"]:
                        numeric_hits += 1
                lev_scores.append(sc["lev_sim"])

            if pred_val:
                pred_non_empty += 1
                if not gt_val:
                    hallucinations += 1

        recall = (primary_hits / gt_non_empty) if gt_non_empty else None
        precision = (primary_hits / pred_non_empty) if pred_non_empty else None
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision is not None and recall is not None and (precision + recall) > 0)
            else (0.0 if gt_non_empty else None)
        )
        exact_acc = (exact_hits / gt_non_empty) if gt_non_empty else None
        num_acc = (numeric_hits / numeric_total) if numeric_total else None
        avg_lev = (sum(lev_scores) / len(lev_scores)) if lev_scores else None
        empty_gt_count = len(gt_items) - gt_non_empty
        halluc_rate = (hallucinations / empty_gt_count) if empty_gt_count else 0.0

        per_field[field] = {
            "type": FIELD_TYPE[field],
            "gt_count": gt_non_empty,
            "pred_count": pred_non_empty,
            "exact_match": exact_acc,
            "numeric_match": num_acc,
            "levenshtein_sim": avg_lev,
            "primary_acc": recall,
            "precision": precision,
            "f1": f1,
            "hallucination_rate": halluc_rate,
        }

    # Aggregate macro scores over fields that have >= 1 ground-truth sample
    active_fields = [f for f, m in per_field.items() if m["gt_count"] > 0]
    key_active = [f for f in KEY_COMPLIANCE_FIELDS if f in active_fields]

    def _macro(field_list, metric_key):
        vals = [per_field[f][metric_key] for f in field_list if per_field[f][metric_key] is not None]
        return (sum(vals) / len(vals)) if vals else 0.0

    summary = {
        "items_evaluated": len(gt_items),
        "active_fields": len(active_fields),
        "macro_exact_match": _macro(active_fields, "exact_match"),
        "macro_primary_acc": _macro(active_fields, "primary_acc"),
        "macro_f1": _macro(active_fields, "f1"),
        "macro_levenshtein": _macro(active_fields, "levenshtein_sim"),
        "key_fields_primary_acc": _macro(key_active, "primary_acc"),
        "key_fields_f1": _macro(key_active, "f1"),
    }

    return {"summary": summary, "per_field": per_field, "errors": errors}


# ---------------------------------------------------------------------------
# Template scaffolder
# ---------------------------------------------------------------------------

def scaffold_template(images_dir: str, out_path: str, group_by_prefix: bool = True):
    """
    Scan a folder of unseen product photos and generate a ready-to-fill
    ground_truth.json template.

    If filenames follow `prod01_front.jpg`, `prod01_back.jpg`, etc.,
    they are automatically grouped under `product_id: "prod01"`.
    """
    img_dir = Path(images_dir)
    if not img_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    imgs = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        raise ValueError(f"No images found in {images_dir}")

    empty_fields = {k: "" for k in ALL_FIELDS}

    if group_by_prefix:
        grouped: Dict[str, List[str]] = {}
        for fn in imgs:
            stem = Path(fn).stem
            prefix = stem.split("_")[0] if "_" in stem else stem
            grouped.setdefault(prefix, []).append(fn)
        records = [
            {"product_id": pid, "images": files, "fields": dict(empty_fields)}
            for pid, files in grouped.items()
        ]
    else:
        records = [{"filename": fn, "fields": dict(empty_fields)} for fn in imgs]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"products": records}, f, indent=2, ensure_ascii=False)

    print(f"Scaffolded ground-truth template with {len(records)} entries ({len(imgs)} images) -> {out_path}")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:5.1f}%" if val is not None else "   -- "


def print_comparison_table(results_by_model: Dict[str, Dict]):
    model_names = list(results_by_model.keys())
    col_w = 24

    print("\n" + "=" * (32 + col_w * len(model_names)))
    print("  BENCHMARK COMPARISON (Primary Acc / Exact / LevSim)")
    print("=" * (32 + col_w * len(model_names)))

    header = f"{'Field':<26} {'N':>3}  " + "".join(f"{m:^{col_w}}" for m in model_names)
    print(header)
    print("-" * len(header))

    first_model = results_by_model[model_names[0]]
    for field in ALL_FIELDS:
        n = first_model["per_field"][field]["gt_count"]
        if n == 0:
            continue
        row = f"{field:<26} {n:>3}  "
        for m in model_names:
            fm = results_by_model[m]["per_field"][field]
            cell = f"{_fmt_pct(fm['primary_acc'])}/{_fmt_pct(fm['exact_match'])}/{_fmt_pct(fm['levenshtein_sim'])}"
            row += f"{cell:^{col_w}}"
        print(row)

    print("-" * len(header))
    for label, key in [
        ("Key Fields Acc (8 fields)", "key_fields_primary_acc"),
        ("Key Fields F1", "key_fields_f1"),
        ("All Fields Primary Acc", "macro_primary_acc"),
        ("All Fields Exact Match", "macro_exact_match"),
        ("All Fields Levenshtein", "macro_levenshtein"),
        ("All Fields Macro F1", "macro_f1"),
    ]:
        row = f"{label:<31}"
        for m in model_names:
            val = results_by_model[m]["summary"][key]
            row += f"{_fmt_pct(val):^{col_w}}"
        print(row)
    print("=" * len(header))


def write_summary_csv(results_by_model: Dict[str, Dict], out_csv: str):
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model", "field", "field_type", "gt_count", "pred_count",
            "primary_acc", "exact_match", "numeric_match", "levenshtein_sim",
            "precision", "f1", "hallucination_rate",
        ])
        for m_name, res in results_by_model.items():
            for field, fm in res["per_field"].items():
                if fm["gt_count"] == 0 and fm["pred_count"] == 0:
                    continue
                writer.writerow([
                    m_name, field, fm["type"], fm["gt_count"], fm["pred_count"],
                    round(fm["primary_acc"], 4) if fm["primary_acc"] is not None else "",
                    round(fm["exact_match"], 4) if fm["exact_match"] is not None else "",
                    round(fm["numeric_match"], 4) if fm["numeric_match"] is not None else "",
                    round(fm["levenshtein_sim"], 4) if fm["levenshtein_sim"] is not None else "",
                    round(fm["precision"], 4) if fm["precision"] is not None else "",
                    round(fm["f1"], 4) if fm["f1"] is not None else "",
                    round(fm["hallucination_rate"], 4),
                ])
    print(f"Wrote CSV summary -> {out_csv}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Benchmark packaging extraction models against unseen ground truth")
    ap.add_argument("--init_template", action="store_true", help="Create a blank ground_truth.json from --images_dir")
    ap.add_argument("--images_dir", default="unseen_test/images", help="Folder of unseen test photos")
    ap.add_argument("--out", default="unseen_test/ground_truth.json", help="Output path for --init_template")
    ap.add_argument("--no_group", action="store_true", help="Do not group images by filename prefix when scaffolding")

    ap.add_argument("--ground_truth", help="Path to filled ground_truth.json")
    ap.add_argument(
        "--pred",
        action="append",
        help="Model prediction file in format `model_name=path/to/preds.jsonl` (repeatable)",
    )
    ap.add_argument("--text_threshold", type=float, default=0.80, help="Levenshtein similarity threshold for text match (default: 0.80)")
    ap.add_argument("--out_json", help="Write full JSON benchmark report")
    ap.add_argument("--out_csv", help="Write per-field CSV summary")
    ap.add_argument("--show_errors", action="store_true", help="Print field-level mismatches for each model")
    ap.add_argument("--max_errors", type=int, default=15, help="Max errors to print per model")
    args = ap.parse_args()

    if args.init_template:
        scaffold_template(args.images_dir, args.out, group_by_prefix=not args.no_group)
        return

    if not args.ground_truth or not args.pred:
        ap.error("Provide --ground_truth and at least one --pred name=path (or use --init_template).")

    gt_items = load_ground_truth(args.ground_truth)
    if not gt_items:
        raise ValueError(f"No valid ground-truth items found in {args.ground_truth}")

    results_by_model = {}
    for spec in args.pred:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            path = spec
            name = Path(path).stem
        preds = load_predictions(path)
        results_by_model[name] = evaluate_model(gt_items, preds, text_threshold=args.text_threshold)

    print_comparison_table(results_by_model)

    if args.show_errors:
        for m_name, res in results_by_model.items():
            errs = res["errors"]
            print(f"\n--- Top Mismatches: {m_name} ({len(errs)} total) ---")
            for e in errs[: args.max_errors]:
                print(f"  [{e['item_id']}] {e['field']}: GT={e['gt']!r} | PRED={e['pred']!r} (sim={e['lev_sim']})")

    if args.out_csv:
        write_summary_csv(results_by_model, args.out_csv)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results_by_model, f, indent=2, ensure_ascii=False)
        print(f"Wrote JSON report -> {args.out_json}")


if __name__ == "__main__":
    main()
