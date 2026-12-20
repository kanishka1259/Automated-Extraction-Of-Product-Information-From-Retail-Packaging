# Unseen Product Test Set (Blind Benchmark)

Use this folder to evaluate how well your models generalize to **brand-new products** that never appeared in `dataset/`.

## 1. Curate 5 New Products (15–20 Photos)
Pick **5 diverse physical products** from your pantry/store (ideally brands/categories not in `dataset/` — e.g. 1 snack pouch, 1 beverage bottle, 1 spice/staple box, 1 personal care item, 1 household cleaner).

Take **3–4 clear photos per product** and save them into `unseen_test/images/` using the `<product_id>_<angle>.jpg` naming convention:

| Product | Recommended Photos |
| :--- | :--- |
| `prod01` | `prod01_front.jpg`, `prod01_back.jpg`, `prod01_dates.jpg`, `prod01_barcode.jpg` |
| `prod02` | `prod02_front.jpg`, `prod02_back.jpg`, `prod02_dates.jpg` |
| `prod03` | `prod03_front.jpg`, `prod03_back.jpg`, `prod03_dates.jpg` |
| `prod04` | `prod04_front.jpg`, `prod04_back.jpg`, `prod04_dates.jpg` |
| `prod05` | `prod05_front.jpg`, `prod05_back.jpg`, `prod05_dates.jpg` |

**Photo Tips:**
- Include at least 1 curved/glossy surface and 1 dot-matrix/inkjet date stamp to test real-world difficulty.
- Keep text readable to the human eye (normal phone camera lighting).

## 2. Generate & Fill Ground Truth
Once your photos are in `unseen_test/images/`, auto-generate your ground-truth file:

```powershell
python benchmark.py --init_template --images_dir unseen_test/images --out unseen_test/ground_truth.json
```

Open `unseen_test/ground_truth.json` and fill in the exact values printed on each of the 5 packages (leave fields `""` if not printed on the package, e.g., `fssai_number` for non-food items). See `ground_truth_template.json` for a filled example.

## 3. Run Models on the Unseen Photos

```powershell
# A. Current Rules-Only baseline
.\venv\Scripts\python.exe extract.py --images_dir unseen_test/images --no_vlm --out_jsonl unseen_test/preds_rules.jsonl --out_csv unseen_test/preds_rules.csv

# B. Hybrid Rules + Gemini VLM
$env:GEMINI_API_KEY="YOUR_KEY"
.\venv\Scripts\python.exe extract.py --images_dir unseen_test/images --out_jsonl unseen_test/preds_vlm.jsonl --out_csv unseen_test/preds_vlm.csv

# C. Fine-tuned model (once trained, save JSONL with the same PackageInfo keys)
# -> unseen_test/preds_finetuned.jsonl
```

## 4. Run Side-by-Side Benchmark

```powershell
python benchmark.py `
  --ground_truth unseen_test/ground_truth.json `
  --pred rules=unseen_test/preds_rules.jsonl `
  --pred hybrid_vlm=unseen_test/preds_vlm.jsonl `
  --out_csv unseen_test/benchmark_summary.csv `
  --out_json unseen_test/benchmark_report.json `
  --show_errors
```

When your fine-tuned model is ready, simply add `--pred finetuned=unseen_test/preds_finetuned.jsonl` to compare all three side-by-side.
