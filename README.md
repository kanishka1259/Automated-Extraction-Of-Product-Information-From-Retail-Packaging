# Automated Extraction of Product Information from Retail Packaging

An end-to-end hybrid computer-vision and VLM pipeline that converts raw Indian retail/FMCG packaging photos (front, back, and inkjet date/batch stamps) into structured, validated product catalog records with automated **FSSAI & Legal Metrology compliance checks**.

---

## Architecture

```text
1–3 Packaging Photos (Front, Back, Date Stamp)
   │
   ├──► Stage 1: Deterministic Barcode Decoder (zxing-cpp)     ──► EAN / UPC (88% hybrid acc)
   ├──► Stage 2: PaddleOCR + Legal Metrology Regex Engine       ──► Consumer Care, FSSAI, Units
   ├──► Stage 3: Vision-Language Model (Qwen2.5-VL-3B QLoRA     ──► Brand, Product, MRP, Dates,
   │             distilled from Qwen2.5-VL-7B, or Gemini Vision)    Ingredients, Allergens
   ├──► Stage 4: Hybrid Merge + Multi-Angle Fusion (compliance.py)
   └──► Stage 5: FSSAI / Expiry / Allergen Validator + Streamlit Dashboard (app.py)
```

---

## Benchmark Results (74 Verified Unseen-Brand Holdout Images)

Evaluated using [`benchmark.py`](benchmark.py) on a brand/FSSAI-disjoint held-out test set (`splits/test_holdout_ground_truth.json`, 0 cross-split brand leakage; full per-field CSV in [`benchmark_4way.csv`](benchmark_4way.csv)):

| Model | Key-8 Compliance Acc | Key-8 F1 | All-Field Acc | All Exact Match | All Levenshtein | All Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rules` (OCR + Regex + ZXing)** | 39.0% | 46.2% | 30.4% | 23.6% | 37.6% | 35.0% |
| **`qwen3b_zeroshot` (Base 3B)** | 54.0% | 56.1% | 42.4% | 28.9% | 51.3% | 44.6% |
| **`qwen3b_lora` (7B-Distilled QLoRA)** | 64.1% | 67.9% | 50.3% | 39.3% | 57.3% | 53.9% |
| **`hybrid_zxing_qwen` (Best)** | **68.6%** | **71.5%** | **52.5%** | **41.5%** | **58.7%** | **55.7%** |

**Key Field Highlights (`hybrid_zxing_qwen`):**
- **Category:** `90.5%` | **Barcode:** `88.0%` | **MRP:** `85.5%` | **Ingredients:** `81.8%`
- **Net Quantity:** `78.7%` | **Expiry / Best Before:** `70.6%` | **FSSAI (Precision):** `91.7%`

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| `app.py` | Streamlit web dashboard (1–3 photo upload, editable catalog card, compliance badges, JSON/CSV export) |
| `compliance.py` | Hybrid merge engine, multi-angle fusion, 14-digit FSSAI state-code validator, expiry calculator, allergen detector, Open Food Facts lookup |
| `extract.py` | CLI hybrid extractor (ZXing + PaddleOCR + Rules + Gemini Vision fallback with `--resume`) |
| `audit_pipeline.py` | Image quality audit (normalized Laplacian sharpness, complete-linkage pHash deduplication, CLIP categorization) |
| `split_dataset.py` | Brand/FSSAI/barcode-disjoint `train` / `val` / `test_holdout` splitter with leakage verification |
| `benchmark.py` | Field-by-field evaluator (Exact Match, Numeric/Unit Match, Indian Date Parsing, Levenshtein, F1) |
| `prepare_vlm_finetune.py` | Prepares resized Qwen2.5-VL multimodal JSONLs and Colab upload bundle |
| `train_qwen25_vl_colab.ipynb` | Google Colab T4 notebook: Zero-Shot 3B + 7B Teacher Auto-Labeling + QLoRA Fine-Tuning + 4-Way Benchmark |

---

## Quick Start

### 1. Install Dependencies
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launch the Interactive Web App
```powershell
streamlit run app.py
```

### 3. CLI Extraction (Single Image or Batch)
```powershell
# Rules-only (offline)
python extract.py --image dataset/0002.jpg --no_vlm

# Hybrid with Gemini Vision
$env:GEMINI_API_KEY="YOUR_API_KEY"
python extract.py --images_dir dataset --audit_csv audit_report.csv --filter_blurry --filter_duplicates --out_jsonl results_vlm.jsonl --resume
```

### 4. Run Benchmark Evaluation
```powershell
python benchmark.py `
  --ground_truth splits/test_holdout_ground_truth.json `
  --pred rules=splits/test_holdout.jsonl `
  --pred hybrid_vlm=results_vlm.jsonl `
  --show_errors
```
