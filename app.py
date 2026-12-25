"""
app.py  -  Retail Packaging Information Extractor & Compliance Dashboard
========================================================================
Interactive Streamlit web app for end-to-end FMCG product cataloging:
  - Drag & drop 1-3 photos of a product (Front, Back, Date/Batch Stamp)
  - Choose extraction engine:
      1. Hybrid: ZXing + PaddleOCR Rules + Gemini Vision
      2. Local Fine-Tuned: ZXing + Rules + Qwen2.5-VL-3B LoRA (GPU recommended)
      3. Fast Offline: ZXing + PaddleOCR Rules only
  - Multi-angle fusion into one canonical product record
  - Automated Legal Metrology & FSSAI compliance badges, expiry calculator,
    allergen tags, and optional Open Food Facts barcode enrichment
  - Live editable catalog card + one-click JSON & CSV export

Run:
    streamlit run app.py
"""

import csv
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st
from PIL import Image, ImageOps

from compliance import (
    ALL_FIELDS,
    evaluate_compliance,
    fuse_multi_angle,
    lookup_open_food_facts,
    merge_hybrid_record,
)

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Retail Packaging Extractor & Compliance Validator",
    page_icon="📦",
    layout="wide",
)

st.markdown(
    """
    <style>
    .badge-pass { background:#14532d; color:#dcfce7; padding:4px 10px; border-radius:6px; font-weight:600; font-size:0.85rem; }
    .badge-warn { background:#78350f; color:#fef3c7; padding:4px 10px; border-radius:6px; font-weight:600; font-size:0.85rem; }
    .badge-fail { background:#7f1d1d; color:#fee2e2; padding:4px 10px; border-radius:6px; font-weight:600; font-size:0.85rem; }
    .allergen-pill { display:inline-block; background:#7c2d12; color:#ffedd5; padding:3px 10px; border-radius:999px; margin:2px 4px 2px 0; font-size:0.82rem; font-weight:600; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Model Loaders
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading PaddleOCR engine...")
def get_ocr_engine():
    from extract import build_ocr
    return build_ocr()


@st.cache_resource(show_spinner="Loading local Qwen2.5-VL-3B LoRA model...")
def get_local_qwen_model(adapter_dir: str):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    base_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    processor = AutoProcessor.from_pretrained(
        adapter_dir if os.path.exists(adapter_dir) else base_id,
        min_pixels=256 * 28 * 28,
        max_pixels=768 * 28 * 28,
    )
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_id, quantization_config=bnb, device_map="auto", torch_dtype=dtype
    )
    if adapter_dir and os.path.exists(adapter_dir):
        model = PeftModel.from_pretrained(base_model, adapter_dir)
    else:
        model = base_model
    model.eval()
    return model, processor


def run_local_qwen_single(model, processor, image_path: str) -> Dict[str, str]:
    import re
    import torch
    from qwen_vl_utils import process_vision_info

    system_prompt = (
        "You are an expert retail packaging information extractor for Indian Legal Metrology "
        "and FSSAI labels. Carefully inspect the entire image including rotated or inkjet text. "
        "Return ONLY valid JSON with the exact 17 required keys."
    )
    user_prompt = (
        "Extract every visible product detail from this retail packaging photo. "
        "Return ONLY valid JSON with these exact 17 keys: barcode, category, brand, product_name, "
        "mrp, net_quantity, mfg_date, expiry_or_best_before, batch_number, "
        "manufacturer_packer_importer, consumer_care, fssai_number, ingredients, allergens, "
        "nutrition_facts, warnings_safety, warranty."
    )
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": user_prompt}]},
    ]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    imgs, _ = process_vision_info(msgs)
    inputs = processor(text=[text], images=imgs, padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    trimmed = gen_ids[:, inputs["input_ids"].shape[1]:]
    raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        return json.loads(m.group(0)) if m else {}


def extract_one_image(
    image_path: str,
    engine_mode: str,
    api_key: str,
    gemini_model: str,
    lora_dir: str,
) -> Dict[str, str]:
    from extract import apply_rules, call_vlm, decode_barcode, run_ocr

    barcode = decode_barcode(image_path)
    ocr = get_ocr_engine()
    lines = run_ocr(ocr, image_path)
    rules_out = apply_rules(lines, barcode_pre=barcode)

    vlm_out = None
    if engine_mode == "Hybrid: ZXing + Rules + Gemini Vision" and api_key:
        try:
            vlm_out = call_vlm(image_path, api_key=api_key, existing=rules_out, model=gemini_model)
        except Exception as e:
            st.warning(f"Gemini Vision fallback failed ({e}); using ZXing + Rules.")
    elif engine_mode == "Hybrid: ZXing + Rules + Local Qwen2.5-VL LoRA":
        try:
            model, processor = get_local_qwen_model(lora_dir)
            vlm_out = run_local_qwen_single(model, processor, image_path)
        except Exception as e:
            st.warning(f"Local Qwen2.5-VL failed ({e}); using ZXing + Rules.")

    return merge_hybrid_record(vlm_record=vlm_out, rules_record=rules_out, zxing_barcode=barcode)


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Engine Settings")
    engine_mode = st.selectbox(
        "Extraction Backend",
        [
            "Hybrid: ZXing + Rules + Gemini Vision",
            "Hybrid: ZXing + Rules + Local Qwen2.5-VL LoRA",
            "Fast Offline: ZXing + PaddleOCR Rules Only",
        ],
    )

    api_key = ""
    gemini_model = "gemini-3.8-flash"
    lora_dir = "qwen25_vl_3b_distilled_lora"

    if engine_mode == "Hybrid: ZXing + Rules + Gemini Vision":
        api_key = st.text_input(
            "Gemini API Key",
            value=os.environ.get("GEMINI_API_KEY", ""),
            type="password",
            help="Required for Gemini Vision fallback. Leave blank to run Rules-only.",
        )
        gemini_model = st.text_input("Gemini Model", value="gemini-3.8-flash")
    elif engine_mode == "Hybrid: ZXing + Rules + Local Qwen2.5-VL LoRA":
        lora_dir = st.text_input("LoRA Adapter Folder", value="qwen25_vl_3b_distilled_lora")
        st.caption("Requires local CUDA GPU (or falls back to Rules if unavailable).")

    enable_off = st.checkbox(
        "Enrich via Open Food Facts (Barcode Lookup)",
        value=True,
        help="Automatically queries Open Food Facts when an EAN/UPC barcode is decoded.",
    )

    st.divider()
    st.subheader("Benchmark Performance")
    st.caption("74 Verified Unseen-Brand Holdout Images")
    st.metric("Hybrid ZXing + Qwen2.5-VL LoRA", "68.6%", "+29.6% vs Rules")
    st.caption("MRP 85.5% · Ingredients 81.8% · Barcode 88.0% · Category 90.5%")


# ---------------------------------------------------------------------------
# Main Header & Upload
# ---------------------------------------------------------------------------

st.title("📦 Retail Packaging Information Extractor")
st.caption(
    "Upload 1–3 photos of the same product (Front, Back, Date/Batch Stamp) for "
    "multi-angle extraction, FSSAI & Legal Metrology compliance checks, and catalog export."
)

uploaded_files = st.file_uploader(
    "Upload Packaging Photos (JPG / PNG / WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

if "extracted_record" not in st.session_state:
    st.session_state.extracted_record = None
if "off_data" not in st.session_state:
    st.session_state.off_data = None
if "angle_count" not in st.session_state:
    st.session_state.angle_count = 0

if uploaded_files:
    cols = st.columns(min(len(uploaded_files), 3))
    for idx, uf in enumerate(uploaded_files[:3]):
        with cols[idx]:
            im = ImageOps.exif_transpose(Image.open(uf))
            st.image(im, caption=f"Angle {idx + 1}: {uf.name}", use_container_width=True)

    if st.button("Extract & Validate Product", type="primary", use_container_width=True):
        angle_results: List[Dict[str, str]] = []
        with st.spinner(f"Running {engine_mode} across {len(uploaded_files)} photo(s)..."):
            for uf in uploaded_files:
                suffix = Path(uf.name).suffix or ".jpg"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uf.getvalue())
                    tmp_path = tmp.name
                try:
                    res = extract_one_image(tmp_path, engine_mode, api_key, gemini_model, lora_dir)
                    angle_results.append(res)
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

        fused = fuse_multi_angle(angle_results)

        off_info = None
        if enable_off and fused.get("barcode"):
            with st.spinner(f"Looking up barcode {fused['barcode']} on Open Food Facts..."):
                off_info = lookup_open_food_facts(fused["barcode"])
            if off_info:
                # Fill missing fields from Open Food Facts without overwriting visible label text
                for k in ("brand", "product_name", "net_quantity", "ingredients", "allergens", "nutrition_facts"):
                    if not fused.get(k) and off_info.get(k):
                        fused[k] = off_info[k]

        st.session_state.extracted_record = fused
        st.session_state.off_data = off_info
        st.session_state.angle_count = len(uploaded_files)


# ---------------------------------------------------------------------------
# Results, Editable Catalog Card & Compliance Dashboard
# ---------------------------------------------------------------------------

if st.session_state.extracted_record:
    rec = st.session_state.extracted_record
    st.divider()
    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    # Left: Editable Product Catalog Form
    with left_col:
        st.subheader(f"Editable Product Catalog ({st.session_state.angle_count} angle(s) fused)")
        if st.session_state.off_data:
            st.info(
                f"Enriched via Open Food Facts: [{st.session_state.off_data['barcode']}]"
                f"({st.session_state.off_data['source_url']})"
            )

        edited: Dict[str, str] = {}
        c1, c2 = st.columns(2)
        with c1:
            edited["brand"] = st.text_input("Brand", value=rec.get("brand", ""))
            edited["category"] = st.selectbox(
                "Category",
                ["food_beverage", "cosmetics_personal_care", "household_cleaning", "electronics", "stationery", "other"],
                index=(
                    ["food_beverage", "cosmetics_personal_care", "household_cleaning", "electronics", "stationery", "other"].index(
                        rec.get("category", "food_beverage")
                    )
                    if rec.get("category") in ["food_beverage", "cosmetics_personal_care", "household_cleaning", "electronics", "stationery", "other"]
                    else 0
                ),
            )
            edited["mrp"] = st.text_input("MRP", value=rec.get("mrp", ""))
            edited["mfg_date"] = st.text_input("Mfg / Packed Date", value=rec.get("mfg_date", ""))
            edited["batch_number"] = st.text_input("Batch / Lot Number", value=rec.get("batch_number", ""))

        with c2:
            edited["product_name"] = st.text_input("Product Name", value=rec.get("product_name", ""))
            edited["barcode"] = st.text_input("Barcode (EAN/UPC)", value=rec.get("barcode", ""))
            edited["net_quantity"] = st.text_input("Net Quantity", value=rec.get("net_quantity", ""))
            edited["expiry_or_best_before"] = st.text_input(
                "Expiry / Best Before", value=rec.get("expiry_or_best_before", "")
            )
            edited["fssai_number"] = st.text_input("FSSAI License (14 digits)", value=rec.get("fssai_number", ""))

        edited["manufacturer_packer_importer"] = st.text_area(
            "Manufacturer / Packer / Importer", value=rec.get("manufacturer_packer_importer", ""), height=68
        )
        edited["consumer_care"] = st.text_input("Consumer Care", value=rec.get("consumer_care", ""))
        edited["ingredients"] = st.text_area("Ingredients", value=rec.get("ingredients", ""), height=80)
        edited["allergens"] = st.text_input("Allergen Statement", value=rec.get("allergens", ""))
        edited["nutrition_facts"] = st.text_area("Nutrition Facts", value=rec.get("nutrition_facts", ""), height=75)
        w1, w2 = st.columns(2)
        with w1:
            edited["warnings_safety"] = st.text_input("Warnings / Safety", value=rec.get("warnings_safety", ""))
        with w2:
            edited["warranty"] = st.text_input("Warranty", value=rec.get("warranty", ""))

        st.session_state.extracted_record = edited

    # Right: Live Compliance & Export Panel
    with right_col:
        report = evaluate_compliance(edited)
        st.subheader("Compliance & Shelf-Life Check")

        m1, m2 = st.columns(2)
        m1.metric("Compliance Score", f"{report['compliance_score']}%")
        exp = report["expiry"]
        exp_label = {
            "valid": "VALID",
            "expiring_soon": "EXPIRING SOON",
            "expired": "EXPIRED",
            "unknown": "UNKNOWN",
        }[exp["status"]]
        m2.metric("Expiry Status", exp_label, exp.get("expiry_date_computed") or None)

        # Checklist badges
        for chk in report["checks"]:
            badge_cls = f"badge-{chk['status']}"
            badge_txt = chk["status"].upper()
            st.markdown(
                f"<div style='margin-bottom:8px;'>"
                f"<span class='{badge_cls}'>{badge_txt}</span> "
                f"<strong>{chk['name']}</strong><br/>"
                f"<span style='font-size:0.86rem; opacity:0.85;'>{chk['detail']}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Allergen Pills
        st.markdown("**Detected Allergens:**")
        if report["allergens_detected"]:
            pills = "".join(
                f"<span class='allergen-pill'>⚠️ {a}</span>" for a in report["allergens_detected"]
            )
            st.markdown(pills, unsafe_allow_html=True)
        else:
            st.caption("No major FSSAI allergens detected in extracted text.")

        st.divider()
        st.subheader("Export Verified Record")

        export_payload = {
            "product": edited,
            "compliance": {
                "score": report["compliance_score"],
                "overall_status": report["overall_status"],
                "expiry": report["expiry"],
                "fssai": report["fssai"],
                "allergens_detected": report["allergens_detected"],
            },
        }
        json_bytes = json.dumps(export_payload, indent=2, ensure_ascii=False).encode("utf-8")

        csv_buf = io.StringIO()
        writer = csv.DictWriter(csv_buf, fieldnames=ALL_FIELDS)
        writer.writeheader()
        writer.writerow({k: edited.get(k, "") for k in ALL_FIELDS})
        csv_bytes = csv_buf.getvalue().encode("utf-8")

        e1, e2 = st.columns(2)
        e1.download_button(
            "Download JSON",
            data=json_bytes,
            file_name="product_catalog_record.json",
            mime="application/json",
            use_container_width=True,
        )
        e2.download_button(
            "Download CSV",
            data=csv_bytes,
            file_name="product_catalog_record.csv",
            mime="text/csv",
            use_container_width=True,
        )
