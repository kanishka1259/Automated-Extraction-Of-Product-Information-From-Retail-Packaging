"""
export_corrections_to_paddle.py

Converts exported Label Studio annotations (JSON) into:
  1. PaddleOCR Text Recognition training set (rec/crops/ + train_list.txt / val_list.txt)
  2. PaddleOCR Text Detection training set (det/ + train_list.txt / val_list.txt)
  3. Ground-truth Structured Entity Dataset (ie_ground_truth.json) for evaluating downstream parsers.

Usage:
    python export_corrections_to_paddle.py \
        --annotations_json exported_ls_annotations.json \
        --images_dir ./dataset \
        --output_dir ./dataset_paddle \
        --val_split 0.15
"""

import argparse
import json
import os
import random
from pathlib import Path
from PIL import Image


def parse_label_studio_export(export_path, images_dir):
    """
    Parse Label Studio JSON export into normalized OCR regions and structured metadata.
    """
    with open(export_path, 'r', encoding='utf-8') as f:
        tasks = json.load(f)

    parsed_records = []

    for task in tasks:
        # Extract image filename from task data
        image_uri = task.get("data", {}).get("image", "")
        filename = os.path.basename(image_uri)
        if "?" in filename:
            # Handle query params if any
            filename = filename.split("?")[0]

        image_path = os.path.join(images_dir, filename)
        if not os.path.exists(image_path):
            # Check without directory prefix or directly in images_dir
            candidates = list(Path(images_dir).glob(f"*{filename}*"))
            if candidates:
                image_path = str(candidates[0])
            else:
                continue

        try:
            with Image.open(image_path) as im:
                img_w, img_h = im.size
        except Exception:
            continue

        annotations = task.get("annotations", [])
        if not annotations:
            # Fall back to predictions if exported without completed annotations
            annotations = task.get("predictions", [])

        if not annotations:
            continue

        # Use the latest annotation submission
        latest_ann = annotations[-1]
        results = latest_ann.get("result", [])

        # Map regions by region ID
        regions_by_id = {}
        structured_fields = {}

        for item in results:
            val_type = item.get("type")
            from_name = item.get("from_name")
            reg_id = item.get("id")
            val = item.get("value", {})

            if from_name == "bbox" and val_type == "rectanglelabels":
                x = (val.get("x", 0) / 100.0) * img_w
                y = (val.get("y", 0) / 100.0) * img_h
                w = (val.get("width", 0) / 100.0) * img_w
                h = (val.get("height", 0) / 100.0) * img_h
                regions_by_id.setdefault(reg_id, {})["bbox"] = [
                    int(max(0, x)),
                    int(max(0, y)),
                    int(min(img_w, x + w)),
                    int(min(img_h, y + h))
                ]
            elif from_name == "transcription" and val_type == "textarea":
                texts = val.get("text", [])
                text_content = texts[0] if texts else ""
                regions_by_id.setdefault(reg_id, {})["text"] = text_content
            elif from_name == "category" and val_type == "choices":
                choices = val.get("choices", [])
                if choices:
                    structured_fields["category"] = choices[0]
            elif val_type == "textarea":
                # Structured fields (e.g. mrp, fssai_number, brand, etc.)
                texts = val.get("text", [])
                structured_fields[from_name] = texts[0] if texts else ""

        # Consolidate valid text regions
        valid_regions = []
        for reg_id, reg in regions_by_id.items():
            bbox = reg.get("bbox")
            text = reg.get("text", "").strip()
            if bbox and text:
                valid_regions.append({
                    "id": reg_id,
                    "bbox": bbox,
                    "text": text
                })

        parsed_records.append({
            "image_path": image_path,
            "filename": filename,
            "width": img_w,
            "height": img_h,
            "regions": valid_regions,
            "structured_fields": structured_fields
        })

    return parsed_records


def export_paddle_datasets(records, output_dir, val_split=0.15, seed=42):
    """
    Generate PaddleOCR recognition and detection dataset structures.
    """
    random.seed(seed)
    random.shuffle(records)

    split_idx = int(len(records) * (1 - val_split))
    train_records = records[:split_idx]
    val_records = records[split_idx:]

    out_path = Path(output_dir)
    rec_crops_dir = out_path / "rec" / "crops"
    rec_crops_dir.mkdir(parents=True, exist_ok=True)
    det_dir = out_path / "det"
    det_dir.mkdir(parents=True, exist_ok=True)

    # 1. Process Recognition (REC) dataset
    def process_rec(records_subset, subset_name):
        list_file = out_path / "rec" / f"{subset_name}_list.txt"
        lines = []
        crop_count = 0

        for rec in records_subset:
            try:
                img = Image.open(rec["image_path"]).convert("RGB")
            except Exception:
                continue

            for idx, r in enumerate(rec["regions"]):
                x1, y1, x2, y2 = r["bbox"]
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = img.crop((x1, y1, x2, y2))
                crop_fname = f"{Path(rec['filename']).stem}_{idx:03d}.jpg"
                crop_path = rec_crops_dir / crop_fname
                crop.save(crop_path, quality=95)

                # PaddleOCR REC format: relative_path\ttranscription
                rel_crop_path = f"crops/{crop_fname}"
                clean_text = r["text"].replace("\t", " ").replace("\n", " ").strip()
                lines.append(f"{rel_crop_path}\t{clean_text}\n")
                crop_count += 1

        with open(list_file, "w", encoding="utf-8") as f:
            f.writelines(lines)
        return crop_count

    # 2. Process Detection (DET) dataset
    def process_det(records_subset, subset_name):
        list_file = det_dir / f"{subset_name}_list.txt"
        lines = []

        for rec in records_subset:
            det_items = []
            for r in rec["regions"]:
                x1, y1, x2, y2 = r["bbox"]
                # Convert (x1, y1, x2, y2) to 4 polygon points
                points = [
                    [x1, y1],
                    [x2, y1],
                    [x2, y2],
                    [x1, y2]
                ]
                det_items.append({
                    "transcription": r["text"],
                    "points": points
                })

            json_str = json.dumps(det_items, ensure_ascii=False)
            lines.append(f"{rec['image_path']}\t{json_str}\n")

        with open(list_file, "w", encoding="utf-8") as f:
            f.writelines(lines)
        return len(lines)

    train_crops = process_rec(train_records, "train")
    val_crops = process_rec(val_records, "val")

    train_det = process_det(train_records, "train")
    val_det = process_det(val_records, "val")

    # 3. Ground-truth Structured Entity Dataset (for extraction benchmark)
    ie_dataset = []
    for r in records:
        ie_dataset.append({
            "filename": r["filename"],
            "image_path": r["image_path"],
            "ocr_text_lines": [reg["text"] for reg in r["regions"]],
            "entities": r["structured_fields"]
        })

    ie_file = out_path / "ie_ground_truth.json"
    with open(ie_file, "w", encoding="utf-8") as f:
        json.dump(ie_dataset, f, ensure_ascii=False, indent=2)

    print("\n=== PADDLE EXPORT COMPLETED ===")
    print(f"Total image records: {len(records)} (Train: {len(train_records)}, Val: {len(val_records)})")
    print(f"PaddleOCR REC crops: {train_crops} train crops, {val_crops} val crops -> {out_path / 'rec'}")
    print(f"PaddleOCR DET records: {train_det} train, {val_det} val -> {det_dir}")
    print(f"Information Extraction ground-truth -> {ie_file}")


def main():
    ap = argparse.ArgumentParser(description="Export Label Studio annotations to PaddleOCR training formats")
    ap.add_argument("--annotations_json", required=True, help="Path to exported Label Studio annotations JSON")
    ap.add_argument("--images_dir", default="dataset", help="Path to images directory")
    ap.add_argument("--output_dir", default="dataset_paddle", help="Target output directory")
    ap.add_argument("--val_split", type=float, default=0.15, help="Validation set split ratio")
    args = ap.parse_args()

    print(f"Parsing annotations from '{args.annotations_json}'...")
    records = parse_label_studio_export(args.annotations_json, args.images_dir)
    print(f"Successfully loaded {len(records)} annotated records.")

    if not records:
        print("No valid annotated records found. Please check annotations file.")
        return

    export_paddle_datasets(records, args.output_dir, val_split=args.val_split)


if __name__ == "__main__":
    main()
