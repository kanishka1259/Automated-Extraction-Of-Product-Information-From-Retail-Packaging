"""
extract.py  -  Hybrid Packaging Information Extractor
======================================================
Cascade:
  1. Barcode decoder         (zxing-cpp)       -- instant verified EAN/UPC
  2. PaddleOCR + Rule Engine                   -- fast, deterministic Legal Metrology & FSSAI fields
  3. Confidence gate         -- if >= confidence_threshold filled -> stop
  4. Gemini Vision (VLM)     (google-genai)    -- resolves missing/complex semantic fields (Brand, Product Name, Dates)
  5. Pydantic schema validator + normaliser

Usage:
    python extract.py --image dataset/0002.jpg --api_key YOUR_GEMINI_API_KEY
    python extract.py --images_dir dataset --out_csv results.csv --api_key YOUR_KEY
    python extract.py --image img.jpg --no_vlm   # OCR+Rules only, no API call
"""

import argparse
import csv
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

# Windows UTF-8 console fix
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch  # must come before paddleocr on Windows
from PIL import Image

# PaddleX CPU static-graph fix (OneDNN PIR bug on Windows)
try:
    import paddlex.inference.models.runners.paddle_static.runner as _r

    _orig = _r.PaddleStaticRunner._create

    def _safe_create(self):
        self._config["run_mode"] = "paddle"
        self._config["enable_new_ir"] = False
        return _orig(self)

    _r.PaddleStaticRunner._create = _safe_create
except Exception:
    pass

from paddleocr import PaddleOCR
from pydantic import BaseModel, field_validator


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class PackageInfo(BaseModel):
    filename: str = ""
    barcode: str = ""
    category: str = ""
    brand: str = ""
    product_name: str = ""
    mrp: str = ""
    net_quantity: str = ""
    mfg_date: str = ""
    expiry_or_best_before: str = ""
    batch_number: str = ""
    manufacturer_packer_importer: str = ""
    consumer_care: str = ""
    fssai_number: str = ""
    ingredients: str = ""
    allergens: str = ""
    nutrition_facts: str = ""
    warnings_safety: str = ""
    warranty: str = ""
    source: str = ""  # "rules" | "vlm" | "rules+vlm"

    @field_validator("fssai_number")
    @classmethod
    def validate_fssai(cls, v: str) -> str:
        v = re.sub(r"\D", "", v)
        return v if len(v) == 14 else ""

    @field_validator("mrp")
    @classmethod
    def normalise_mrp(cls, v: str) -> str:
        m = re.search(r"\d+(?:[.,]\d{1,2})?", v)
        if m:
            val = m.group(0).replace(",", ".")
            return "Rs. " + val
        return v


# ---------------------------------------------------------------------------
# Stage 1 - Barcode
# ---------------------------------------------------------------------------

def decode_barcode(image_path: str) -> str:
    try:
        import zxingcpp
        img = Image.open(image_path).convert("RGB")
        results = zxingcpp.read_barcodes(img)
        if results:
            return results[0].text.strip()
    except Exception:
        pass
    return ""


# ---------------------------------------------------------------------------
# Stage 2 - PaddleOCR + Rule Engine
# ---------------------------------------------------------------------------

_PATTERNS = {
    "mrp": re.compile(
        r"(?:m\.?r\.?p\.?|max(?:imum)?\s*retail\s*price|rs\.?|₹|inr)"
        r"\s*[:.]?\s*(?:rs\.?|₹)?\s*(\d+(?:[.,]\d{1,2})?)",
        re.IGNORECASE,
    ),
    "fssai": re.compile(
        r"(?:fssai|lic(?:ence)?\s*(?:no\.?|number|#)?)\s*[:.\-]?\s*(\d{14})",
        re.IGNORECASE,
    ),
    "fssai_standalone": re.compile(r"\b(1\d{13})\b"),
    "net_qty": re.compile(
        r"(?:net\s*(?:wt\.?|weight|qty\.?|quantity|content|vol(?:ume)?|mass)?)"
        r"\s*[:.]?\s*(\d+(?:\.\d+)?\s*"
        r"(?:kg|g|gm|gms|grams|ml|l|ltr|litre|litres|oz|fl\s*oz|pieces|pcs|units|n))\b",
        re.IGNORECASE,
    ),
    "net_qty_fb": re.compile(
        r"\b(\d+(?:\.\d+)?\s*(?:kg|g|gm|gms|ml|l|ltr))\b", re.IGNORECASE
    ),
    "mfg_date": re.compile(
        r"(?:mfg|mfd|pkd|packed|packaging|manufactured)\s*[:.\-]?\s*"
        r"(\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{1,2}[/.\-]\d{2,4}"
        r"|[a-zA-Z]{3,9}\s*['\-]?\d{2,4})",
        re.IGNORECASE,
    ),
    "expiry": re.compile(
        r"(?:exp(?:iry)?|use\s*by|best\s*before|expiry\s*date)\s*[:.\-]?\s*"
        r"(\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{1,2}[/.\-]\d{2,4}"
        r"|[a-zA-Z]{3,9}\s*['\-]?\d{2,4}"
        r"|\d+\s*(?:months|days|weeks|years)(?:\s*from\s*(?:mfg|packaging|pkd|date))?)",
        re.IGNORECASE,
    ),
    "batch": re.compile(
        r"(?:batch\s*(?:no\.?|number|#)?|lot\s*(?:no\.?|number|#)?|b\.?\s*no\.?)"
        r"\s*[:.\-]?\s*([A-Za-z0-9/\-]+)",
        re.IGNORECASE,
    ),
    "phone": re.compile(
        r"(\b1800[- ]?\d{3}[- ]?\d{3,4}\b|\b\+?91[- ]?[6-9]\d{9}\b"
        r"|\b0\d{2,4}[- ]?\d{6,8}\b)"
    ),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "website": re.compile(
        r"\b(?:https?://)?(?:www\.)[a-zA-Z0-9-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?\b",
        re.IGNORECASE,
    ),
    "barcode_num": re.compile(r"\b(890\d{10}|\d{12}|\d{13})\b"),
    "mfg_prefix": re.compile(
        r"(?:mfd\.?\s*by|mfg\.?\s*by|manufactured\s*by|packed\s*by"
        r"|marketed\s*by|imported\s*by|mktd\s*by)",
        re.IGNORECASE,
    ),
}

# Words that indicate generic packaging instructions or sections (not brand or product name)
_BOILERPLATE_SUBSTRINGS = [
    "ingred", "nutri", "direct", "serv", "rda", "store", "keep", "licen", "fssai",
    "mrp", "net wt", "batch", "packed", "market", "manuf", "phone", "email", "web",
    "care", "custom", "feedback", "warn", "recyc", "veg", "table", "protein",
    "sugar", "fat", "energy", "per 100", "best before", "use by", "lic no",
    "complaint", "suggest", "address", "road", "city", "india", "pack", "proof",
    "moist", "qualit", "owner", "fortif", "matter", "mktd", "mfd", "mfg", "by:",
    "for complaints", "branch", "regd"
]


def run_ocr(ocr_engine: PaddleOCR, image_path: str, max_dim: int = 1600) -> list:
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size

    tmp_path = None
    if max(orig_w, orig_h) > max_dim:
        scale = max_dim / max(orig_w, orig_h)
        fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        with Image.open(image_path) as im2:
            resized = im2.resize(
                (int(orig_w * scale), int(orig_h * scale)),
                Image.Resampling.BILINEAR,
            )
            resized.save(tmp_path, quality=90)
        target = tmp_path
    else:
        target = image_path

    try:
        results = list(ocr_engine.predict(target))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    if not results:
        return []
    return [str(t).strip() for t in results[0].get("rec_texts", []) if str(t).strip()]


def apply_rules(lines: list, barcode_pre: str = "", category_hint: str = "") -> dict:
    text = " \n ".join(lines)
    out = {k: "" for k in [
        "category", "brand", "product_name", "mrp", "net_quantity",
        "mfg_date", "expiry_or_best_before", "batch_number",
        "manufacturer_packer_importer", "consumer_care", "barcode",
        "fssai_number", "ingredients", "allergens", "nutrition_facts",
        "warnings_safety", "warranty",
    ]}
    out["barcode"] = barcode_pre
    out["category"] = category_hint

    # FSSAI
    m = _PATTERNS["fssai"].search(text)
    if m:
        out["fssai_number"] = m.group(1)
    else:
        m2 = _PATTERNS["fssai_standalone"].search(text)
        if m2 and any(k in text.lower() for k in ["fssai", "lic", "food"]):
            out["fssai_number"] = m2.group(1)

    # Category fallback heuristic
    if not out["category"]:
        if out["fssai_number"] or any(k in text.lower() for k in ["ingredient", "nutri", "food", "edible"]):
            out["category"] = "food_beverage"

    # MRP
    m = _PATTERNS["mrp"].search(text)
    if m:
        out["mrp"] = "Rs. " + m.group(1).replace(",", ".")
    else:
        for ln in lines:
            m = _PATTERNS["mrp"].search(ln)
            if m:
                out["mrp"] = "Rs. " + m.group(1).replace(",", ".")
                break

    # Net qty
    m = _PATTERNS["net_qty"].search(text)
    if m:
        out["net_quantity"] = m.group(1).strip()
    else:
        m = _PATTERNS["net_qty_fb"].search(text)
        if m:
            out["net_quantity"] = m.group(1).strip()

    # Dates
    m = _PATTERNS["mfg_date"].search(text)
    if m:
        out["mfg_date"] = m.group(1).strip()
    m = _PATTERNS["expiry"].search(text)
    if m:
        out["expiry_or_best_before"] = m.group(1).strip()

    # Batch
    m = _PATTERNS["batch"].search(text)
    if m:
        b = m.group(1).strip()
        bl = b.lower()
        if len(b) > 1 and bl not in ("no", "no.", "number", "code", "date", "pkg", "pkd", "mfg", "na"):
            out["batch_number"] = b

    # Consumer care
    parts = []
    m = _PATTERNS["phone"].search(text)
    if m:
        parts.append("Phone: " + m.group(1).strip())
    m = _PATTERNS["email"].search(text)
    if m:
        parts.append("Email: " + m.group(0).strip())
    m = _PATTERNS["website"].search(text)
    if m:
        parts.append("Web: " + m.group(0).strip())
    out["consumer_care"] = " | ".join(parts)

    # Manufacturer
    mfg_lines = [ln for ln in lines if _PATTERNS["mfg_prefix"].search(ln)]
    out["manufacturer_packer_importer"] = "\n".join(mfg_lines)

    # Ingredients
    ing, capture = [], False
    for ln in lines:
        ll = ln.lower()
        if "ingredient" in ll:
            capture = True
            ing.append(ln)
        elif capture:
            if any(k in ll for k in ["nutrition", "allergen", "mfg", "mrp", "lic", "net wt", "consumer"]):
                capture = False
            else:
                ing.append(ln)
    out["ingredients"] = " ".join(ing)

    # Allergens
    allergen_kws = ["allergen", "contains wheat", "contains milk", "contains nuts",
                    "contains soy", "contains gluten", "may contain"]
    out["allergens"] = " ".join(
        ln for ln in lines if any(w in ln.lower() for w in allergen_kws)
    )

    # Nutrition
    nutri, cap_n = [], False
    for ln in lines:
        ll = ln.lower()
        if any(k in ll for k in ["nutri", "energy (kcal)", "carbohydrate", "protein", "total fat", "sugar"]):
            cap_n = True
            nutri.append(ln)
        elif cap_n:
            if any(k in ll for k in ["ingredient", "mfg", "mrp", "fssai", "packed by"]):
                cap_n = False
            else:
                nutri.append(ln)
    out["nutrition_facts"] = "\n".join(nutri[:12])

    # Barcode fallback (ensure it is not a phone number or FSSAI)
    if not out["barcode"]:
        for ln in lines:
            m = _PATTERNS["barcode_num"].search(ln)
            if m:
                cand = m.group(1)
                # Ignore if starts with phone prefixes or matches FSSAI
                if cand != out["fssai_number"] and not cand.startswith(("1800", "01800", "91")):
                    out["barcode"] = cand
                    break

    # Brand / Product Candidate Extraction (Boilerplate-filtered)
    # Check marketed by / mfd by company name first
    mfg_m = re.search(
        r"(?:marketed\s*by|mfd\.?\s*by|manufactured\s*by|mktd\s*by)\s*[:.\-]?\s*([A-Za-z0-9\s&.,\'\-]+?)(?:,|\.|\n|$)",
        text,
        re.IGNORECASE,
    )
    mfg_brand = ""
    if mfg_m:
        mb = mfg_m.group(1).strip()
        mb_clean = re.sub(r"\b(?:pvt|private|ltd|limited|llp|inc|co|corp)\b.*$", "", mb, flags=re.IGNORECASE).strip(" .,-")
        if 2 < len(mb_clean) < 30 and not any(k in mb_clean.lower() for k in ["office", "regd", "address", "branch"]):
            mfg_brand = mb_clean

    valid_top = []
    for ln in lines[:8]:
        s = ln.strip()
        if len(s) < 3 or len(s) > 40:
            continue
        if re.search(r"\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}", s):  # Date pattern
            continue
        if re.match(r"^[0-9\W]+$", s):  # Only digits / punctuation
            continue
        if re.search(r"\b[A-Z0-9]{5,}\b", s) and any(c.isdigit() for c in s):  # Inkjet batch code
            continue
        sl = s.lower()
        if any(b in sl for b in _BOILERPLATE_SUBSTRINGS):
            continue
        valid_top.append(s)

    if valid_top:
        out["brand"] = valid_top[0]
        if len(valid_top) > 1:
            out["product_name"] = valid_top[1]
    elif mfg_brand:
        out["brand"] = mfg_brand

    return out


_KEY_FIELDS = ["mrp", "net_quantity", "mfg_date", "expiry_or_best_before", "fssai_number", "brand", "product_name"]


def rules_confidence(fields: dict) -> float:
    filled = sum(1 for f in _KEY_FIELDS if fields.get(f))
    return filled / len(_KEY_FIELDS)


# ---------------------------------------------------------------------------
# Stage 3 - Gemini VLM fallback
# ---------------------------------------------------------------------------

_VLM_PROMPT = (
    "You are an expert at reading Indian packaged food/product labels. "
    "Carefully examine the image and extract the following structured information. "
    "Return ONLY a valid JSON object with EXACTLY these keys "
    '(leave empty string "" if not visible):\n\n'
    "{\n"
    '  "category": "food_beverage | cosmetics_personal_care | household_cleaning | electronics | stationery | other",\n'
    '  "brand": "",\n'
    '  "product_name": "",\n'
    '  "mrp": "e.g. Rs. 45.00",\n'
    '  "net_quantity": "e.g. 200 g or 500 ml",\n'
    '  "mfg_date": "",\n'
    '  "expiry_or_best_before": "",\n'
    '  "batch_number": "",\n'
    '  "manufacturer_packer_importer": "",\n'
    '  "consumer_care": "",\n'
    '  "barcode": "",\n'
    '  "fssai_number": "14-digit number only",\n'
    '  "ingredients": "",\n'
    '  "allergens": "",\n'
    '  "nutrition_facts": "key nutrients per serving",\n'
    '  "warnings_safety": "",\n'
    '  "warranty": ""\n'
    "}\n\n"
    "Rules:\n"
    "- fssai_number must be exactly 14 digits; otherwise leave blank.\n"
    "- If multiple sides are visible, extract from all.\n"
    "- Return ONLY the JSON, no extra text or markdown fences."
)

_VLM_MERGE_PROMPT = (
    "You are completing a partially-extracted packaging label record.\n"
    "Fields already extracted by the OCR rule engine (some may be empty):\n"
    "{existing_json}\n\n"
    "Now look at the image carefully and ONLY fill in the missing or empty fields "
    "(especially brand, product_name, category, mrp, net_quantity, dates, fssai_number). "
    "Return ONLY a valid JSON object with exactly the same keys, keeping existing "
    "accurate non-empty values unchanged. Return ONLY the JSON, no markdown fences, no explanation."
)


def call_vlm(
    image_path: str,
    api_key: str,
    existing: Optional[dict] = None,
    model: str = "gemini-3.8-flash",
    max_retries: int = 3,
    client=None,
) -> dict:
    from google import genai
    from google.genai import types

    if client is None:
        client = genai.Client(api_key=api_key)

    with open(image_path, "rb") as fh:
        image_bytes = fh.read()
    ext = Path(image_path).suffix.lower().lstrip(".")
    mime_type = "image/jpeg" if ext in ("jpg", "jpeg") else ("image/" + ext)

    if existing:
        prompt = _VLM_MERGE_PROMPT.format(
            existing_json=json.dumps(existing, ensure_ascii=False, indent=2)
        )
    else:
        prompt = _VLM_PROMPT

    last_err = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt,
                ],
            )
            raw = response.text.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            return json.loads(raw)
        except Exception as e:
            last_err = e
            err_str = str(e)
            # Don't retry permanent client/model errors (400/401/403/404)
            if any(code in err_str for code in ("404", "403", "401", "400", "NOT_FOUND", "INVALID_ARGUMENT")):
                raise
            if attempt < max_retries - 1:
                wait_s = 2 ** (attempt + 1)
                print(f"  Transient VLM error ({e}); retrying in {wait_s}s...")
                time.sleep(wait_s)
    raise last_err


# ---------------------------------------------------------------------------
# Stage 4 - Merge + Validate
# ---------------------------------------------------------------------------

def merge_and_validate(
    filename: str,
    barcode: str,
    rules_fields: dict,
    vlm_fields: Optional[dict],
    source: str,
) -> PackageInfo:
    merged = dict(rules_fields)
    if vlm_fields:
        for k, v in vlm_fields.items():
            if v and not merged.get(k):
                merged[k] = v
            # If rules brand looked like boilerplate or empty, override with VLM
            elif k in ("brand", "product_name", "category") and v:
                merged[k] = v
    if barcode:
        merged["barcode"] = barcode
    merged["filename"] = filename
    merged["source"] = source
    return PackageInfo(**{k: merged.get(k, "") for k in PackageInfo.model_fields})


# ---------------------------------------------------------------------------
# Main pipeline function
# ---------------------------------------------------------------------------

def extract_single(
    image_path: str,
    ocr_engine: PaddleOCR,
    api_key: Optional[str] = None,
    confidence_threshold: float = 0.6,
    no_vlm: bool = False,
    vlm_model: str = "gemini-3.8-flash",
    category_hint: str = "",
    verbose: bool = True,
    vlm_client=None,
) -> PackageInfo:
    path = str(image_path)
    fname = Path(path).name

    if verbose:
        print("\n" + "-" * 60)
        print("  Processing: " + fname)

    barcode = decode_barcode(path)
    if barcode and verbose:
        print("  Barcode (ZXing): " + barcode)

    lines = run_ocr(ocr_engine, path)
    if verbose:
        print("  OCR lines detected: " + str(len(lines)))

    rules_out = apply_rules(lines, barcode_pre=barcode, category_hint=category_hint)
    conf = rules_confidence(rules_out)
    if verbose:
        filled_kf = sum(1 for f in _KEY_FIELDS if rules_out.get(f))
        print("  Rules confidence: " + str(round(conf * 100)) + "% (" + str(filled_kf) + "/" + str(len(_KEY_FIELDS)) + " key fields)")

    vlm_out = None
    source = "rules"

    if not no_vlm and api_key and conf < confidence_threshold:
        if verbose:
            print("  Confidence below threshold -> invoking Gemini Vision (" + vlm_model + ")...")
        try:
            vlm_out = call_vlm(path, api_key=api_key, existing=rules_out, model=vlm_model, client=vlm_client)
            source = "rules+vlm"
            if verbose:
                filled_count = sum(1 for v in vlm_out.values() if v)
                print("  Gemini Vision resolved " + str(filled_count) + " fields")
        except Exception as e:
            print("  VLM invocation failed: " + str(e))
    elif not no_vlm and not api_key and conf < confidence_threshold:
        if verbose:
            print("  Low confidence (" + str(round(conf * 100)) + "%), but no GEMINI_API_KEY provided -> rules only.")

    result = merge_and_validate(fname, barcode, rules_out, vlm_out, source)

    if verbose:
        print("  Brand: " + (result.brand or "--") + "  | Product: " + (result.product_name or "--"))
        print("  MRP: " + (result.mrp or "--") + "  | Net Qty: " + (result.net_quantity or "--"))
        print("  FSSAI: " + (result.fssai_number or "--") + "  | Barcode: " + (result.barcode or "--"))
        print("  Mfg: " + (result.mfg_date or "--") + "  | Exp: " + (result.expiry_or_best_before or "--"))

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_ocr() -> PaddleOCR:
    print("Initializing PaddleOCR...")
    return PaddleOCR(lang="en")


def main():
    ap = argparse.ArgumentParser(
        description="Hybrid FMCG Packaging Information Extractor"
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to a single image")
    group.add_argument("--images_dir", help="Directory of images (batch mode)")

    ap.add_argument("--out_json", help="Write single result to JSON file")
    ap.add_argument("--out_jsonl", default="results.jsonl", help="Batch JSONL output")
    ap.add_argument("--out_csv", default="results.csv", help="Batch CSV output")

    ap.add_argument("--audit_csv", default="audit_report.csv", help="Audit report for blur & duplicate filtering")
    ap.add_argument("--filter_blurry", action="store_true", help="Skip images flagged as blurry in audit report")
    ap.add_argument("--filter_duplicates", action="store_true", help="Skip images flagged as duplicates in audit report")
    ap.add_argument("--max_images", type=int, default=None, help="Limit number of images processed")

    ap.add_argument("--api_key", default=os.environ.get("GEMINI_API_KEY"), help="Gemini API Key for Vision fallback")
    ap.add_argument("--vlm_model", default="gemini-3.8-flash", help="Gemini VLM model (default: gemini-3.8-flash)")
    ap.add_argument("--no_vlm", action="store_true", help="Disable VLM fallback entirely")
    ap.add_argument("--resume", action="store_true", help="Skip images already present in --out_jsonl")
    ap.add_argument("--vlm_delay", type=float, default=0.0, help="Optional delay (seconds) between VLM calls")
    ap.add_argument(
        "--confidence_threshold", type=float, default=0.6,
        help="Rule confidence below which VLM is invoked (default: 0.6)"
    )
    ap.add_argument("--quiet", action="store_true", help="Suppress per-image verbose logging")
    args = ap.parse_args()

    # Load audit metadata
    audit_meta = {}
    if os.path.exists(args.audit_csv):
        with open(args.audit_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                audit_meta[row["filename"]] = {
                    "is_blurry": row.get("is_blurry", row.get("low_quality", "False")).lower() == "true",
                    "is_duplicate": row.get("is_duplicate", row.get("is_likely_duplicate", "False")).lower() == "true",
                    "category": row.get("category") or row.get("predicted_category") or "food_beverage",
                }

    ocr = build_ocr()

    if args.image:
        meta = audit_meta.get(Path(args.image).name, {})
        result = extract_single(
            args.image, ocr,
            api_key=args.api_key,
            confidence_threshold=args.confidence_threshold,
            no_vlm=args.no_vlm,
            vlm_model=args.vlm_model,
            category_hint=meta.get("category", ""),
            verbose=not args.quiet,
        )
        data = result.model_dump()
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print("Saved to " + args.out_json)
        else:
            print(json.dumps(data, ensure_ascii=False, indent=2))
        return

    # Batch Mode
    images_dir = Path(args.images_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)

    selected = []
    skipped_blurry = 0
    skipped_dup = 0
    for p in all_images:
        meta = audit_meta.get(p.name, {})
        if args.filter_blurry and meta.get("is_blurry", False):
            skipped_blurry += 1
            continue
        if args.filter_duplicates and meta.get("is_duplicate", False):
            skipped_dup += 1
            continue
        selected.append(p)

    if args.max_images:
        selected = selected[: args.max_images]

    # Load existing records if resuming
    existing_by_fn = {}
    if args.resume and args.out_jsonl and os.path.exists(args.out_jsonl):
        with open(args.out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    fn = rec.get("filename", "")
                    if fn:
                        existing_by_fn[fn] = PackageInfo(**{k: rec.get(k, "") for k in PackageInfo.model_fields})
        print(f"Resuming from '{args.out_jsonl}': {len(existing_by_fn)} images already completed.")

    # Reuse single Gemini client across batch
    vlm_client = None
    if not args.no_vlm and args.api_key:
        try:
            from google import genai
            vlm_client = genai.Client(api_key=args.api_key)
        except Exception as e:
            print(f"Warning: Could not initialize Gemini client ({e})")

    print("\nBatch Extraction:")
    print(f"  Total images available: {len(all_images)}")
    if args.filter_blurry:
        print(f"  Skipped blurry images:  {skipped_blurry}")
    if args.filter_duplicates:
        print(f"  Skipped duplicate images: {skipped_dup}")
    print(f"  Selected for extraction: {len(selected)}")
    print(f"  VLM fallback enabled:    {not args.no_vlm and bool(args.api_key)} (model: {args.vlm_model})")

    results = list(existing_by_fn.values())
    mode = "a" if (args.resume and existing_by_fn) else "w"
    jsonl_fh = open(args.out_jsonl, mode, encoding="utf-8") if args.out_jsonl else None

    try:
        for img_path in selected:
            if img_path.name in existing_by_fn:
                continue
            meta = audit_meta.get(img_path.name, {})
            try:
                r = extract_single(
                    str(img_path), ocr,
                    api_key=args.api_key,
                    confidence_threshold=args.confidence_threshold,
                    no_vlm=args.no_vlm,
                    vlm_model=args.vlm_model,
                    category_hint=meta.get("category", ""),
                    verbose=not args.quiet,
                    vlm_client=vlm_client,
                )
                results.append(r)
                if jsonl_fh:
                    jsonl_fh.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")
                    jsonl_fh.flush()
                if args.vlm_delay > 0 and "vlm" in r.source:
                    time.sleep(args.vlm_delay)
            except Exception as e:
                print("  Failed " + img_path.name + ": " + str(e))
    finally:
        if jsonl_fh:
            jsonl_fh.close()

    if args.out_jsonl:
        print("Saved " + str(len(results)) + " records -> " + args.out_jsonl)

    # Save CSV
    if args.out_csv:
        fields = list(PackageInfo.model_fields.keys())
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in results:
                writer.writerow(r.model_dump())
        print("Wrote CSV -> " + args.out_csv)

    print("\n================== EXTRACTION SUMMARY ==================")
    print("Total processed: " + str(len(results)))
    for field in _KEY_FIELDS + ["category", "barcode", "consumer_care"]:
        count = sum(1 for r in results if getattr(r, field))
        pct = (100 * count // len(results)) if results else 0
        print("  " + field.ljust(32) + str(count).rjust(4) + " / " + str(len(results)).rjust(4) + "  (" + str(pct) + "%)")
    vlm_used = sum(1 for r in results if "vlm" in r.source)
    print("  VLM invocations: " + str(vlm_used) + " / " + str(len(results)))


if __name__ == "__main__":
    main()
