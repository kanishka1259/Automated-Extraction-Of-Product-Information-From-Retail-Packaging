"""
prepare_label_studio_tasks.py

Runs PaddleOCR over raw supermarket/food package images and
extracts candidate fields using specialized Indian Legal Metrology + FSSAI
regex and heuristic rules. Generates a Label Studio pre-annotated task file
(ls_tasks.json) for rapid human verification.

Usage:
    python prepare_label_studio_tasks.py \
        --images_dir ./dataset \
        --audit_csv ./audit_report.csv \
        --out_tasks ls_tasks.json \
        --served_url_prefix "/data/local-files/?d=dataset"
"""

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from PIL import Image

# Force UTF-8 for console output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Import PyTorch first to prevent Windows DLL conflicts
import torch

# Fix for PaddleX static inference runner on Windows CPU
try:
    import paddlex.inference.models.runners.paddle_static.runner as _paddlex_runner
    _orig_create = _paddlex_runner.PaddleStaticRunner._create

    def _safe_create(self):
        self._config['run_mode'] = 'paddle'
        self._config['enable_new_ir'] = False
        return _orig_create(self)

    _paddlex_runner.PaddleStaticRunner._create = _safe_create
except Exception:
    pass

from paddleocr import PaddleOCR


# ==============================================================================
# RULE-BASED EXTRACTION ENGINE (Legal Metrology + FSSAI Compliance)
# ==============================================================================

RE_MRP = re.compile(
    r'(?:m\.?r\.?p\.?|max(?:imum)?\s*retail\s*price|rs\.?|₹|inr)\s*[:.]?\s*(?:rs\.?|₹)?\s*(\d+(?:[.,]\d{1,2})?)',
    re.IGNORECASE
)

RE_FSSAI = re.compile(
    r'(?:fssai|lic(?:ence)?\s*(?:no\.?|number|#)?)\s*[:.\-]?\s*(\d{14})',
    re.IGNORECASE
)
RE_FSSAI_STANDALONE = re.compile(r'\b(1\d{13})\b')

RE_NET_QTY = re.compile(
    r'(?:net\s*(?:wt\.?|weight|qty\.?|quantity|content|vol(?:ume)?|mass)?)\s*[:.]?\s*(\d+(?:\.\d+)?\s*(?:kg|g|gm|gms|grams|ml|l|ltr|litre|litres|oz|fl\s*oz|pieces|pcs|units|n))\b',
    re.IGNORECASE
)
RE_UNIT_FALLBACK = re.compile(
    r'\b(\d+(?:\.\d+)?\s*(?:kg|g|gm|gms|ml|l|ltr))\b',
    re.IGNORECASE
)

RE_MFG_DATE = re.compile(
    r'(?:mfg|mfd|pkd|packed|packaging|mfg\s*date|date\s*of\s*mfg|manufactured)\s*[:.\-]?\s*(\d{1,2}[\/\.\-]\d{1,2}[\/\.\-]\d{2,4}|\d{1,2}[\/\.\-]\d{2,4}|[a-zA-Z]{3,9}\s*[\'\-]?\d{2,4})',
    re.IGNORECASE
)

RE_EXPIRY_DATE = re.compile(
    r'(?:exp(?:iry)?|use\s*by|best\s*before|expiry\s*date)\s*[:.\-]?\s*(\d{1,2}[\/\.\-]\d{1,2}[\/\.\-]\d{2,4}|\d{1,2}[\/\.\-]\d{2,4}|[a-zA-Z]{3,9}\s*[\'\-]?\d{2,4}|\d+\s*(?:months|days|weeks|years)\s*(?:from\s*(?:mfg|packaging|pkd|date))?)',
    re.IGNORECASE
)

RE_BATCH_NO = re.compile(
    r'(?:batch\s*(?:no\.?|number|#)?|lot\s*(?:no\.?|number|#)?|b\.?\s*no\.?)\s*[:.\-]?\s*([A-Za-z0-9\-\/]+)',
    re.IGNORECASE
)

RE_EMAIL = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
RE_PHONE = re.compile(r'(?:toll\s*free|care|helpline|phone|tel|call)?\s*[:.\-]?\s*(\b1800[- ]?\d{3}[- ]?\d{3,4}\b|\b\+?91[- ]?[6-9]\d{9}\b|\b0\d{2,4}[- ]?\d{6,8}\b)', re.IGNORECASE)
RE_WEBSITE = re.compile(r'\b(?:https?:\/\/)?(?:www\.)[a-zA-Z0-9-]+\.[a-zA-Z]{2,}(?:\/[^\s]*)?\b', re.IGNORECASE)

RE_BARCODE = re.compile(r'\b(\d{8}|\d{12}|\d{13})\b')


def extract_structured_fields(ocr_lines, initial_category="unknown"):
    """
    Extract structured Legal Metrology and FSSAI metadata from OCR text lines.
    """
    full_text = " \n ".join(ocr_lines)
    extracted = {
        "category": initial_category if initial_category != "unknown" else "food",
        "brand": "",
        "product_name": "",
        "mrp": "",
        "net_quantity": "",
        "mfg_date": "",
        "expiry_or_best_before": "",
        "batch_number": "",
        "manufacturer_packer_importer": "",
        "consumer_care": "",
        "barcode": "",
        "fssai_number": "",
        "ingredients": "",
        "allergens": "",
        "nutrition_facts": "",
        "warnings_safety": "",
        "warranty": "",
        "_raw_ocr_text": full_text
    }

    # 1. FSSAI License Number
    fssai_match = RE_FSSAI.search(full_text)
    if fssai_match:
        extracted["fssai_number"] = fssai_match.group(1)
    else:
        standalone_fssai = RE_FSSAI_STANDALONE.search(full_text)
        if standalone_fssai and any(k in full_text.lower() for k in ["fssai", "lic", "license", "licence", "food"]):
            extracted["fssai_number"] = standalone_fssai.group(1)

    # 2. MRP
    mrp_match = RE_MRP.search(full_text)
    if mrp_match:
        val = mrp_match.group(1).replace(',', '.')
        extracted["mrp"] = f"₹ {val}"
    else:
        for line in ocr_lines:
            m = RE_MRP.search(line)
            if m:
                extracted["mrp"] = f"₹ {m.group(1).replace(',', '.')}"
                break

    # 3. Net Quantity
    net_match = RE_NET_QTY.search(full_text)
    if net_match:
        extracted["net_quantity"] = net_match.group(1).strip()
    else:
        unit_match = RE_UNIT_FALLBACK.search(full_text)
        if unit_match:
            extracted["net_quantity"] = unit_match.group(1).strip()

    # 4. Mfg Date
    mfg_match = RE_MFG_DATE.search(full_text)
    if mfg_match:
        extracted["mfg_date"] = mfg_match.group(1).strip()

    # 5. Expiry / Best Before
    exp_match = RE_EXPIRY_DATE.search(full_text)
    if exp_match:
        extracted["expiry_or_best_before"] = exp_match.group(1).strip()

    # 6. Batch Number
    batch_match = RE_BATCH_NO.search(full_text)
    if batch_match:
        b_val = batch_match.group(1).strip()
        if len(b_val) > 1 and not b_val.lower().startswith(('date', 'pkg', 'pkd', 'mfg')):
            extracted["batch_number"] = b_val

    # 7. Consumer Care Details (Phone, Email, Website)
    consumer_parts = []
    phone_match = RE_PHONE.search(full_text)
    if phone_match:
        consumer_parts.append(f"Phone: {phone_match.group(1).strip()}")
    email_match = RE_EMAIL.search(full_text)
    if email_match:
        consumer_parts.append(f"Email: {email_match.group(0).strip()}")
    web_match = RE_WEBSITE.search(full_text)
    if web_match:
        consumer_parts.append(f"Web: {web_match.group(0).strip()}")
    if consumer_parts:
        extracted["consumer_care"] = " | ".join(consumer_parts)

    # 8. Ingredients
    ing_lines = []
    capture_ing = False
    for line in ocr_lines:
        line_lower = line.lower()
        if "ingredient" in line_lower:
            capture_ing = True
            ing_lines.append(line)
        elif capture_ing:
            if any(term in line_lower for term in ["nutrition", "allergen", "mfg", "mrp", "lic", "net wt", "consumer"]):
                capture_ing = False
            else:
                ing_lines.append(line)
    if ing_lines:
        extracted["ingredients"] = " ".join(ing_lines)

    # 9. Allergens
    allergen_lines = []
    for line in ocr_lines:
        line_lower = line.lower()
        if any(w in line_lower for w in ["allergen", "contains wheat", "contains milk", "contains nuts", "contains soy", "contains gluten", "may contain"]):
            allergen_lines.append(line.strip())
    if allergen_lines:
        extracted["allergens"] = " ".join(allergen_lines)

    # 10. Nutrition Facts
    nutri_lines = []
    capture_nutri = False
    for line in ocr_lines:
        line_lower = line.lower()
        if any(k in line_lower for k in ["nutri", "energy (kcal)", "carbohydrate", "protein (g)", "total fat", "sugar"]):
            capture_nutri = True
            nutri_lines.append(line)
        elif capture_nutri:
            if any(k in line_lower for k in ["ingredient", "mfg", "mrp", "fssai", "packed by", "lic no"]):
                capture_nutri = False
            else:
                nutri_lines.append(line)
    if nutri_lines:
        extracted["nutrition_facts"] = "\n".join(nutri_lines[:12])

    # 11. Manufacturer / Packer / Importer
    mfg_lines = []
    for line in ocr_lines:
        line_lower = line.lower()
        if any(prefix in line_lower for prefix in ["mfd. by", "mfg. by", "manufactured by", "packed by", "marketed by", "imported by", "mktd by"]):
            mfg_lines.append(line.strip())
    if mfg_lines:
        extracted["manufacturer_packer_importer"] = " \n ".join(mfg_lines)

    # 12. Barcode
    for line in ocr_lines:
        bc_match = RE_BARCODE.search(line)
        if bc_match and bc_match.group(1) != extracted["fssai_number"]:
            extracted["barcode"] = bc_match.group(1)
            break

    # 13. Brand / Product Name Candidates (Heuristic from top prominent lines)
    if len(ocr_lines) > 0:
        top_candidates = [l.strip() for l in ocr_lines[:4] if len(l.strip()) > 2 and not any(k in l.lower() for k in ["mrp", "net", "mfg", "fssai", "exp", "batch", "veg", "quality"])]
        if len(top_candidates) >= 1:
            extracted["brand"] = top_candidates[0]
        if len(top_candidates) >= 2:
            extracted["product_name"] = top_candidates[1]

    return extracted


# ==============================================================================
# OCR EXECUTION & TASK EXPORT
# ==============================================================================

def run_ocr(ocr_engine, image_path, max_dim=1600):
    """
    Run PaddleOCR on an image (optionally scaled for speed) and return
    bounding boxes in original image coordinates and recognized texts.
    """
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size

    # Check if scaling is needed for fast processing
    scale_factor = 1.0
    tmp_path = None

    if max(orig_w, orig_h) > max_dim:
        scale_factor = max_dim / max(orig_w, orig_h)
        scaled_w = int(orig_w * scale_factor)
        scaled_h = int(orig_h * scale_factor)

        with Image.open(image_path) as im:
            scaled_im = im.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)
            fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
            os.close(fd)
            scaled_im.save(tmp_path, quality=90)
        target_path = tmp_path
    else:
        target_path = str(image_path)

    try:
        results = list(ocr_engine.predict(target_path))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    regions = []
    texts = []

    if not results:
        return regions, texts

    res_dict = results[0]
    rec_texts = res_dict.get("rec_texts", [])
    rec_scores = res_dict.get("rec_scores", [])
    rec_boxes = res_dict.get("rec_boxes", [])

    for i in range(len(rec_texts)):
        text = str(rec_texts[i]).strip()
        score = float(rec_scores[i]) if i < len(rec_scores) else 1.0

        if i < len(rec_boxes):
            box = rec_boxes[i]
            # [x1, y1, x2, y2]
            x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            # Map back to original image dimensions
            orig_x1 = x1 / scale_factor
            orig_y1 = y1 / scale_factor
            orig_x2 = x2 / scale_factor
            orig_y2 = y2 / scale_factor

            regions.append({
                "x": orig_x1,
                "y": orig_y1,
                "width": orig_x2 - orig_x1,
                "height": orig_y2 - orig_y1,
                "text": text,
                "confidence": score
            })
            texts.append(text)

    return regions, texts


def to_label_studio_task(image_rel_path, served_url_prefix, img_w, img_h, regions, predicted_json):
    """Format single image OCR result into Label Studio pre-annotated task JSON format."""
    image_url = f"{served_url_prefix}/{image_rel_path}".replace("//", "/")
    if not image_url.startswith("http") and not image_url.startswith("/"):
        image_url = f"/{image_url}"

    result_items = []
    for i, r in enumerate(regions):
        region_id = f"region_{i}"
        x_pct = 100 * r["x"] / img_w
        y_pct = 100 * r["y"] / img_h
        w_pct = 100 * r["width"] / img_w
        h_pct = 100 * r["height"] / img_h

        # Bounding box
        result_items.append({
            "id": region_id,
            "type": "rectanglelabels",
            "from_name": "bbox",
            "to_name": "image",
            "original_width": img_w,
            "original_height": img_h,
            "value": {
                "x": x_pct,
                "y": y_pct,
                "width": w_pct,
                "height": h_pct,
                "rotation": 0,
                "rectanglelabels": ["text_line"]
            },
        })

        # Text line transcription
        result_items.append({
            "id": region_id,
            "type": "textarea",
            "from_name": "transcription",
            "to_name": "image",
            "original_width": img_w,
            "original_height": img_h,
            "value": {
                "x": x_pct,
                "y": y_pct,
                "width": w_pct,
                "height": h_pct,
                "rotation": 0,
                "text": [r["text"]]
            },
        })

    return {
        "data": {
            "image": image_url,
            "predicted_json": json.dumps(predicted_json, indent=2, ensure_ascii=False),
        },
        "predictions": [
            {
                "model_version": "paddleocr-rules-v1",
                "result": result_items
            }
        ],
    }


def load_audit_metadata(audit_csv_path):
    """Load categories and filter blur/duplicate flags from audit_report.csv if available."""
    metadata = {}
    if not audit_csv_path or not os.path.exists(audit_csv_path):
        return metadata

    with open(audit_csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row.get("filename", "")
            metadata[fname] = {
                "category": row.get("category") or row.get("predicted_category") or "food",
                "is_duplicate": (row.get("is_duplicate") or row.get("is_likely_duplicate", "False")).lower() == "true",
                "is_blurry": (row.get("is_blurry") or row.get("low_quality", "False")).lower() == "true",
            }
    return metadata


def main():
    ap = argparse.ArgumentParser(description="Generate Label Studio tasks with OCR draft annotations")
    ap.add_argument("--images_dir", default="dataset", help="Directory containing package images")
    ap.add_argument("--audit_csv", default="audit_report.csv", help="Path to audit_report.csv")
    ap.add_argument("--out_tasks", default="ls_tasks.json", help="Output tasks JSON file for Label Studio")
    ap.add_argument("--served_url_prefix", default="/data/local-files/?d=dataset", help="Label Studio served URL prefix")
    ap.add_argument("--filter_blurry", action="store_true", help="Skip images flagged as blurry in audit CSV")
    ap.add_argument("--filter_duplicates", action="store_true", help="Skip images flagged as duplicates in audit CSV")
    ap.add_argument("--max_dim", type=int, default=1600, help="Max image dimension for OCR inference scaling")
    ap.add_argument("--max_images", type=int, default=None, help="Limit number of images processed (for testing)")
    ap.add_argument("--lang", default="en", help="PaddleOCR language code")
    args = ap.parse_args()

    print(f"Loading audit metadata from '{args.audit_csv}'...")
    audit_meta = load_audit_metadata(args.audit_csv)

    images_dir = Path(args.images_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)

    print(f"Found {len(image_paths)} total images in '{images_dir}'")

    # Optional filtering
    selected_paths = []
    for p in image_paths:
        meta = audit_meta.get(p.name, {})
        if args.filter_blurry and meta.get("is_blurry", False):
            continue
        if args.filter_duplicates and meta.get("is_duplicate", False):
            continue
        selected_paths.append(p)

    if args.max_images:
        selected_paths = selected_paths[:args.max_images]

    print(f"Initializing PaddleOCR (lang='{args.lang}')...")
    ocr = PaddleOCR(lang=args.lang)

    tasks = []
    print(f"Processing {len(selected_paths)} images...")
    for idx, p in enumerate(selected_paths, start=1):
        try:
            with Image.open(p) as im:
                img_w, img_h = im.size
        except Exception as e:
            print(f"[{idx}/{len(selected_paths)}] Skipping unreadable image {p.name}: {e}")
            continue

        meta = audit_meta.get(p.name, {})
        category = meta.get("category", "food")

        regions, texts = run_ocr(ocr, p, max_dim=args.max_dim)
        structured_draft = extract_structured_fields(texts, initial_category=category)

        task = to_label_studio_task(
            image_rel_path=p.name,
            served_url_prefix=args.served_url_prefix,
            img_w=img_w,
            img_h=img_h,
            regions=regions,
            predicted_json=structured_draft
        )
        tasks.append(task)
        print(f"[{idx}/{len(selected_paths)}] {p.name}: {len(regions)} regions detected | Draft: {structured_draft.get('mrp', '')} | {structured_draft.get('fssai_number', '')}")

    with open(args.out_tasks, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)

    print(f"\n=======================================================")
    print(f"Successfully generated {len(tasks)} tasks -> '{args.out_tasks}'")
    print(f"Label Studio Configuration -> 'label_studio_config.xml'")
    print(f"=======================================================")


if __name__ == "__main__":
    main()