"""
compliance.py  -  Hybrid Merge Engine & Indian Packaging Compliance Validator
=============================================================================
Provides:
  1. Hybrid Merge Engine:
     Combines deterministic ZXing barcode + regex consumer_care + VLM
     (Qwen2.5-VL-3B LoRA or Gemini Vision) + multi-angle fusion (front,
     back, date stamp) into one canonical product record.
  2. FSSAI License Validator:
     Checks 14-digit format, license type (1=Central, 2=State), and maps
     the 2-digit Indian state/UT code (digits 2-3).
  3. Automatic Expiry Calculator:
     Parses Mfg Date + Expiry/Best Before (explicit date or shelf-life
     duration like "9 months from mfg" / "60 days") and classifies status
     as Valid / Expiring Soon (<=30 days) / Expired / Unknown.
  4. Allergen Detector:
     Scans both `allergens` and `ingredients` for major FSSAI allergens
     (Milk/Dairy, Wheat/Gluten, Soy, Peanuts, Tree Nuts, Egg, Fish, Crustaceans,
     Sesame, Mustard, Sulphites).
  5. Optional Open Food Facts Barcode Lookup:
     Queries Open Food Facts API v2 when a valid EAN/UPC barcode is decoded.
  6. Overall Legal Metrology & FSSAI Compliance Report:
     Produces structured pass/warn/fail checks + completeness score (0-100%).
"""

import calendar
import datetime as dt
import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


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

# FSSAI 2-digit state / UT codes (digits index 1..3 of 14-digit license)
FSSAI_STATE_CODES: Dict[str, str] = {
    "00": "Central License (All India)",
    "01": "Jammu & Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "11": "Sikkim",
    "12": "Arunachal Pradesh",
    "13": "Nagaland",
    "14": "Manipur",
    "15": "Mizoram",
    "16": "Tripura",
    "17": "Meghalaya",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "25": "Daman & Diu",
    "26": "Dadra & Nagar Haveli",
    "27": "Maharashtra",
    "28": "Andhra Pradesh",
    "29": "Karnataka",
    "30": "Goa",
    "31": "Lakshadweep",
    "32": "Kerala",
    "33": "Tamil Nadu",
    "34": "Puducherry",
    "35": "Andaman & Nicobar Islands",
    "36": "Telangana",
    "37": "Andhra Pradesh (New)",
    "38": "Ladakh",
}

ALLERGEN_PATTERNS: Dict[str, List[str]] = {
    "Milk / Dairy": [
        r"\bmilk\b", r"\bdairy\b", r"\bwhey\b", r"\bcasein\b", r"\blactose\b",
        r"\bbutter\b", r"\bghee\b", r"\bcheese\b", r"\bcurd\b", r"\bpaneer\b", r"\bcream\b",
    ],
    "Wheat / Gluten": [
        r"\bwheat\b", r"\bgluten\b", r"\bmaida\b", r"\batta\b", r"\bsemolina\b",
        r"\bsuji\b", r"\brava\b", r"\bbarley\b", r"\brye\b", r"\boats?\b",
    ],
    "Soy": [
        r"\bsoy\b", r"\bsoya\b", r"\bsoybean\b", r"\bsoyabean\b", r"\blecithin\s*\(?soy",
    ],
    "Peanuts": [
        r"\bpeanut\b", r"\bpeanuts\b", r"\bgroundnut\b", r"\bgroundnuts\b",
    ],
    "Tree Nuts": [
        r"\balmond\b", r"\bcashew\b", r"\bwalnut\b", r"\bpistachio\b",
        r"\bhazelnut\b", r"\bpecan\b", r"\bmacadamia\b", r"\bnuts?\b",
    ],
    "Egg": [r"\begg\b", r"\beggs\b", r"\balbumin\b"],
    "Sesame": [r"\bsesame\b", r"\btil\b"],
    "Mustard": [r"\bmustard\b"],
    "Fish / Shellfish": [r"\bfish\b", r"\bshrimp\b", r"\bprawn\b", r"\bcrab\b", r"\bcrustacean\b"],
    "Sulphites": [r"\bsulphite\b", r"\bsulfite\b", r"\bmetabisulphite\b", r"\b220\b", r"\b223\b"],
}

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


# ---------------------------------------------------------------------------
# 1. Hybrid Merge & Multi-Angle Fusion Engine
# ---------------------------------------------------------------------------

def merge_hybrid_record(
    vlm_record: Optional[Dict[str, Any]],
    rules_record: Optional[Dict[str, Any]],
    zxing_barcode: str = "",
) -> Dict[str, str]:
    """
    Combines VLM extraction (Qwen2.5-VL-3B LoRA or Gemini Vision) with
    deterministic ZXing barcode and regex rules.

    Proven by benchmark_4way.csv:
      - ZXing barcode (88% hybrid vs 52% VLM) overrides VLM barcode.
      - Regex consumer_care (57% rules vs 0% Qwen) fills/overrides weak VLM consumer_care.
      - VLM dominates semantic fields (MRP 85.5%, ingredients 81.8%, expiry 70.6%, brand 59%).
    """
    vlm = vlm_record or {}
    rules = rules_record or {}
    merged: Dict[str, str] = {}

    for field in ALL_FIELDS:
        v_val = str(vlm.get(field, "") or "").strip()
        r_val = str(rules.get(field, "") or "").strip()
        if field == "consumer_care":
            # Prefer structured regex Phone/Email/Web when available
            merged[field] = r_val if r_val else v_val
        elif field == "fssai_number":
            v_dig = re.sub(r"\D", "", v_val)
            r_dig = re.sub(r"\D", "", r_val)
            if len(v_dig) == 14:
                merged[field] = v_dig
            elif len(r_dig) == 14:
                merged[field] = r_dig
            else:
                merged[field] = ""
        elif field == "barcode":
            z_dig = re.sub(r"\D", "", str(zxing_barcode or ""))
            r_dig = re.sub(r"\D", "", r_val)
            v_dig = re.sub(r"\D", "", v_val)
            if len(z_dig) in (8, 12, 13):
                merged[field] = z_dig
            elif len(r_dig) in (8, 12, 13):
                merged[field] = r_dig
            elif len(v_dig) in (8, 12, 13):
                merged[field] = v_dig
            else:
                merged[field] = ""
        else:
            merged[field] = v_val if v_val else r_val

    return merged


def fuse_multi_angle(angle_records: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    Fuse 1-3 photos of the same physical product (front, back, date stamp)
    into one unified canonical product record.
    """
    fused = {k: "" for k in ALL_FIELDS}
    long_text_fields = {
        "ingredients",
        "nutrition_facts",
        "manufacturer_packer_importer",
        "consumer_care",
        "allergens",
        "warnings_safety",
    }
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
            elif field in long_text_fields and len(val) > len(cur):
                fused[field] = val
            elif field == "fssai_number":
                if len(re.sub(r"\D", "", val)) == 14:
                    fused[field] = re.sub(r"\D", "", val)
            elif field == "barcode":
                d = re.sub(r"\D", "", val)
                if len(d) in (8, 12, 13) and len(d) > len(re.sub(r"\D", "", cur)):
                    fused[field] = d
    return fused


# ---------------------------------------------------------------------------
# 2. FSSAI License Validator
# ---------------------------------------------------------------------------

def validate_fssai(fssai_number: str) -> Dict[str, Any]:
    """Validate 14-digit Indian FSSAI number and decode license type + state."""
    digits = re.sub(r"\D", "", str(fssai_number or ""))
    if not digits:
        return {
            "valid": False,
            "status": "missing",
            "fssai": "",
            "license_type": "",
            "state": "",
            "message": "No FSSAI number detected.",
        }
    if len(digits) != 14:
        return {
            "valid": False,
            "status": "invalid",
            "fssai": digits,
            "license_type": "",
            "state": "",
            "message": f"Invalid length ({len(digits)} digits; must be 14).",
        }

    first_digit = digits[0]
    state_code = digits[1:3]
    reg_year = digits[3:5]

    if first_digit == "1":
        lic_type = "Central / State License"
    elif first_digit == "2":
        lic_type = "Basic Registration"
    else:
        return {
            "valid": False,
            "status": "invalid",
            "fssai": digits,
            "license_type": "Unknown",
            "state": "",
            "message": f"Invalid prefix digit '{first_digit}' (must start with 1 or 2).",
        }

    state_name = FSSAI_STATE_CODES.get(state_code, f"Unknown State Code ({state_code})")
    if state_code == "00":
        lic_type = "Central License"

    return {
        "valid": True,
        "status": "valid",
        "fssai": digits,
        "license_type": lic_type,
        "state": state_name,
        "reg_year_hint": f"20{reg_year}",
        "message": f"Valid 14-digit FSSAI ({lic_type} — {state_name}).",
    }


# ---------------------------------------------------------------------------
# 3. Automatic Expiry Calculator
# ---------------------------------------------------------------------------

def _norm_year(y: int) -> int:
    return y + 2000 if y < 100 else y


def _add_months(base_date: dt.date, months: int) -> dt.date:
    month_idx = base_date.month - 1 + months
    year = base_date.year + month_idx // 12
    month = month_idx % 12 + 1
    day = min(base_date.day, calendar.monthrange(year, month)[1])
    return dt.date(year, month, day)


def parse_date(s: str) -> Optional[dt.date]:
    """Parse Indian packaging date formats into a datetime.date."""
    if not s:
        return None
    t = re.sub(r"\s+", " ", str(s).strip().lower())

    # DD/MM/YYYY or DD.MM.YY or DD-MM-YYYY
    m = re.search(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})\b", t)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), _norm_year(int(m.group(3)))
        try:
            return dt.date(y, mo, d)
        except ValueError:
            pass

    # DD Mon YYYY
    m = re.search(r"\b(\d{1,2})\s+([a-z]{3,9})\s*['\-]?\s*(\d{2,4})\b", t)
    if m and m.group(2) in _MONTHS:
        d, mo, y = int(m.group(1)), _MONTHS[m.group(2)], _norm_year(int(m.group(3)))
        try:
            return dt.date(y, mo, d)
        except ValueError:
            pass

    # Mon YYYY or Month 'YY -> assume end of month for expiry conservatism? Use day 1 for Mfg.
    m = re.search(r"\b([a-z]{3,9})\s*['\-/\s]\s*(\d{2,4})\b", t)
    if m and m.group(1) in _MONTHS:
        mo, y = _MONTHS[m.group(1)], _norm_year(int(m.group(2)))
        try:
            return dt.date(y, mo, 1)
        except ValueError:
            pass

    # MM/YYYY or MM/YY
    m = re.search(r"\b(\d{1,2})[/.\-](\d{2,4})\b", t)
    if m:
        mo, y = int(m.group(1)), _norm_year(int(m.group(2)))
        if 1 <= mo <= 12:
            try:
                return dt.date(y, mo, 1)
            except ValueError:
                pass

    return None


def parse_shelf_life_duration(s: str) -> Optional[Tuple[int, str]]:
    if not s:
        return None
    m = re.search(r"(\d+)\s*(day|days|week|weeks|month|months|year|years)\b", str(s).lower())
    if not m:
        return None
    num = int(m.group(1))
    unit = m.group(2).rstrip("s") + "s"
    return (num, unit)


def calculate_expiry_status(
    mfg_date_str: str,
    expiry_str: str,
    reference_date: Optional[dt.date] = None,
    expiring_soon_days: int = 30,
) -> Dict[str, Any]:
    """
    Compute actual expiry date from explicit expiry date OR `mfg_date + best before duration`.
    Returns status in: "valid" | "expiring_soon" | "expired" | "unknown".
    """
    today = reference_date or dt.date.today()
    mfg_dt = parse_date(mfg_date_str)
    exp_dt = parse_date(expiry_str)
    derived_from = "explicit_expiry"

    if exp_dt is None:
        dur = parse_shelf_life_duration(expiry_str)
        if dur and mfg_dt:
            num, unit = dur
            if unit == "days":
                exp_dt = mfg_dt + dt.timedelta(days=num)
            elif unit == "weeks":
                exp_dt = mfg_dt + dt.timedelta(weeks=num)
            elif unit == "months":
                exp_dt = _add_months(mfg_dt, num)
            elif unit == "years":
                exp_dt = _add_months(mfg_dt, num * 12)
            derived_from = f"mfg_date + {num} {unit}"

    if exp_dt is None:
        return {
            "status": "unknown",
            "mfg_date_parsed": mfg_dt.isoformat() if mfg_dt else "",
            "expiry_date_computed": "",
            "days_remaining": None,
            "derived_from": "",
            "message": "Could not compute expiry date (need explicit expiry or Mfg Date + shelf life).",
        }

    days_left = (exp_dt - today).days
    if days_left < 0:
        status = "expired"
        msg = f"EXPIRED {abs(days_left)} day(s) ago (on {exp_dt.isoformat()})."
    elif days_left <= expiring_soon_days:
        status = "expiring_soon"
        msg = f"Expiring soon: {days_left} day(s) left (expires {exp_dt.isoformat()})."
    else:
        status = "valid"
        msg = f"Valid: {days_left} day(s) remaining (expires {exp_dt.isoformat()})."

    return {
        "status": status,
        "mfg_date_parsed": mfg_dt.isoformat() if mfg_dt else "",
        "expiry_date_computed": exp_dt.isoformat(),
        "days_remaining": days_left,
        "derived_from": derived_from,
        "message": msg,
    }


# ---------------------------------------------------------------------------
# 4. Allergen Detector
# ---------------------------------------------------------------------------

def detect_allergens(ingredients: str = "", allergens_text: str = "") -> List[str]:
    """Detect major FSSAI allergens from ingredients list and allergen statements."""
    combined = f"{allergens_text or ''} {ingredients or ''}".lower()
    if not combined.strip():
        return []
    found = []
    for label, patterns in ALLERGEN_PATTERNS.items():
        if any(re.search(p, combined) for p in patterns):
            found.append(label)
    return found


# ---------------------------------------------------------------------------
# 5. Open Food Facts Barcode Lookup (Optional Enrichment)
# ---------------------------------------------------------------------------

def lookup_open_food_facts(barcode: str, timeout: float = 5.0) -> Optional[Dict[str, str]]:
    """
    Query Open Food Facts API v2 for a decoded EAN/UPC barcode.
    Returns normalized enrichment dict, or None if not found / offline.
    """
    digits = re.sub(r"\D", "", str(barcode or ""))
    if len(digits) not in (8, 12, 13):
        return None

    url = f"https://world.openfoodfacts.org/api/v2/product/{digits}.json"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "RetailPackagingExtractor/1.0 (https://github.com/kanishka1259)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None

    if payload.get("status") != 1 or "product" not in payload:
        return None

    p = payload["product"]
    nutriments = p.get("nutriments", {}) or {}
    nutri_parts = []
    if nutriments.get("energy-kcal_100g") is not None:
        nutri_parts.append(f"Energy: {nutriments['energy-kcal_100g']} kcal/100g")
    if nutriments.get("proteins_100g") is not None:
        nutri_parts.append(f"Protein: {nutriments['proteins_100g']} g")
    if nutriments.get("carbohydrates_100g") is not None:
        nutri_parts.append(f"Carbs: {nutriments['carbohydrates_100g']} g")
    if nutriments.get("fat_100g") is not None:
        nutri_parts.append(f"Fat: {nutriments['fat_100g']} g")
    if nutriments.get("sugars_100g") is not None:
        nutri_parts.append(f"Sugars: {nutriments['sugars_100g']} g")

    return {
        "barcode": digits,
        "brand": str(p.get("brands", "") or "").strip(),
        "product_name": str(p.get("product_name", "") or "").strip(),
        "net_quantity": str(p.get("quantity", "") or "").strip(),
        "ingredients": str(p.get("ingredients_text", "") or "").strip(),
        "allergens": str(p.get("allergens", "") or "").replace("en:", "").strip(),
        "nutrition_facts": ", ".join(nutri_parts),
        "source_url": f"https://world.openfoodfacts.org/product/{digits}",
    }


# ---------------------------------------------------------------------------
# 6. Full Compliance Evaluation Report
# ---------------------------------------------------------------------------

def evaluate_compliance(
    record: Dict[str, Any],
    reference_date: Optional[dt.date] = None,
) -> Dict[str, Any]:
    """
    Evaluate Legal Metrology & FSSAI compliance for an extracted product record.
    Returns structured checks, expiry analysis, detected allergens, and overall score.
    """
    category = str(record.get("category", "") or "").lower()
    is_food = category in ("food_beverage", "food", "beverage", "")

    fssai_info = validate_fssai(record.get("fssai_number", ""))
    expiry_info = calculate_expiry_status(
        record.get("mfg_date", ""),
        record.get("expiry_or_best_before", ""),
        reference_date=reference_date,
    )
    allergens_found = detect_allergens(
        record.get("ingredients", ""),
        record.get("allergens", ""),
    )

    checks = []

    def add_check(name: str, passed: bool, severity: str, detail: str):
        checks.append({
            "name": name,
            "status": "pass" if passed else severity,  # "pass" | "warn" | "fail"
            "detail": detail,
        })

    # Mandatory Legal Metrology checks (all packaged commodities)
    mrp_val = str(record.get("mrp", "") or "").strip()
    add_check(
        "MRP Declared",
        bool(re.search(r"\d", mrp_val)),
        "fail",
        mrp_val if mrp_val else "Missing Maximum Retail Price (Rs.).",
    )

    qty_val = str(record.get("net_quantity", "") or "").strip()
    add_check(
        "Net Quantity Declared",
        bool(qty_val),
        "fail",
        qty_val if qty_val else "Missing Net Weight / Volume.",
    )

    mfg_val = str(record.get("mfg_date", "") or "").strip()
    add_check(
        "Mfg / Packed Date",
        bool(mfg_val),
        "warn",
        mfg_val if mfg_val else "Missing manufacturing/packing date.",
    )

    exp_val = str(record.get("expiry_or_best_before", "") or "").strip()
    if expiry_info["status"] == "expired":
        add_check("Expiry / Shelf Life", False, "fail", expiry_info["message"])
    elif expiry_info["status"] == "expiring_soon":
        add_check("Expiry / Shelf Life", False, "warn", expiry_info["message"])
    elif expiry_info["status"] == "valid":
        add_check("Expiry / Shelf Life", True, "pass", expiry_info["message"])
    else:
        add_check(
            "Expiry / Shelf Life",
            bool(exp_val),
            "warn",
            exp_val if exp_val else "Missing expiry or best-before statement.",
        )

    batch_val = str(record.get("batch_number", "") or "").strip()
    add_check(
        "Batch / Lot Number",
        bool(batch_val),
        "warn",
        batch_val if batch_val else "Missing batch/lot code.",
    )

    care_val = str(record.get("consumer_care", "") or "").strip()
    add_check(
        "Consumer Care Contact",
        bool(care_val),
        "warn",
        care_val if care_val else "Missing consumer care phone/email/website.",
    )

    # Food-specific FSSAI checks
    if is_food:
        add_check(
            "FSSAI 14-Digit License",
            fssai_info["valid"],
            "fail",
            fssai_info["message"],
        )
        ing_val = str(record.get("ingredients", "") or "").strip()
        add_check(
            "Ingredients List",
            bool(ing_val),
            "warn",
            f"{len(ing_val)} chars extracted." if ing_val else "Ingredients not visible in uploaded angle(s).",
        )

    passed_count = sum(1 for c in checks if c["status"] == "pass")
    score_pct = round(100.0 * passed_count / max(len(checks), 1), 1)
    has_fail = any(c["status"] == "fail" for c in checks)

    return {
        "compliance_score": score_pct,
        "overall_status": "non_compliant" if has_fail else ("compliant" if score_pct >= 80 else "needs_review"),
        "checks": checks,
        "fssai": fssai_info,
        "expiry": expiry_info,
        "allergens_detected": allergens_found,
    }
