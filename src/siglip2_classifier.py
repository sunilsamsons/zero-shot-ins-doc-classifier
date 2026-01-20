from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List

import torch
import pandas as pd
from PIL import Image
from transformers import AutoModel, AutoProcessor


# =============================
# PROJECT PATHS (FIXED)
# =============================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PAGE1_DIR = PROJECT_ROOT / "data" / "page1_pngs"
RAW_PDF_DIR = PROJECT_ROOT / "data" / "raw_pdfs"

OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_CSV = OUTPUT_DIR / "siglip_doc_results.csv"
OUTPUT_CAT_DIR = OUTPUT_DIR / "classified_pdfs"

MODEL_NAME = "google/siglip-so400m-patch14-384"


# =============================
# Prompt definitions
# =============================
def build_prompts() -> Dict[str, List[str]]:
    return {
        "fnol_claim_intimation": [
            "a first notice of loss insurance form",
            "a claim intimation document reporting a new insurance loss",
            "an insurance incident report used to start a claim",
            "a loss notification form with insured and incident details",
        ],
        "policy_document": [
            "an insurance policy document",
            "a policy declarations or coverage schedule page",
            "an insurance policy showing coverage, limits and deductibles",
        ],
        "adjuster_notes": [
            "insurance adjuster notes document",
            "claims handler notes and investigation summary",
            "an internal insurance claim notes document",
        ],
        "police_report": [
            "a police accident report document",
            "a first information report FIR document",
            "a law enforcement incident or accident report",
        ],
        "medical_report": [
            "a medical report or discharge summary",
            "a hospital medical record document",
            "a clinical report describing diagnosis and treatment",
        ],
        "medical_bill_invoice": [
            "a medical bill or hospital invoice document",
            "a healthcare invoice with treatment charges",
            "a hospital billing statement for medical services",
        ],
        "surveyor_loss_assessor_report": [
            "a surveyor or loss assessor damage assessment report",
            "an insurance inspection report assessing damages",
        ],
        "repair_estimate": [
            "a vehicle or property repair estimate document",
            "a garage quotation for repairs",
            "a damage repair cost estimate",
        ],
        "demand_letter": [
            "a legal demand letter for an insurance claim",
            "a claimant or attorney demand notice",
            "a formal legal compensation demand letter",
        ],
        "email_written_correspondence": [
            "an email communication related to an insurance claim",
            "written correspondence between insurer and claimant",
            "an insurance related email or letter communication",
        ],
    }


# =============================
# Helpers
# =============================
def list_images(folder: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    return [p for p in folder.iterdir() if p.suffix.lower() in exts]


def load_image(p: Path) -> Image.Image:
    return Image.open(p).convert("RGB")


def flatten_prompts(prompt_map: Dict[str, List[str]]):
    labels, prompts = [], []
    for lbl, variants in prompt_map.items():
        for p in variants:
            labels.append(lbl)
            prompts.append(p)
    return labels, prompts


# =============================
# Classification core
# =============================
@torch.inference_mode()
def classify_image(
    image: Image.Image,
    model,
    processor,
    flat_labels,
    flat_prompts,
    device="cpu",
    top_k=5,
):
    inputs = processor(
        text=flat_prompts,
        images=image,
        padding="max_length",
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    out = model(**inputs)
    logits = out.logits_per_image[0]

    class_scores = {}
    for lbl, logit in zip(flat_labels, logits):
        class_scores[lbl] = torch.maximum(class_scores.get(lbl, logit), logit)

    classes = list(class_scores.keys())
    scores = torch.stack([class_scores[c] for c in classes])
    probs = torch.softmax(scores, dim=0)

    ranked = sorted(zip(classes, probs.tolist()), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


# =============================
# Main runner
# =============================
def main():

    if not PAGE1_DIR.exists():
        raise RuntimeError(f"Missing folder: {PAGE1_DIR}")
    if not RAW_PDF_DIR.exists():
        raise RuntimeError(f"Missing folder: {RAW_PDF_DIR}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_CAT_DIR.mkdir(parents=True, exist_ok=True)

    images = list_images(PAGE1_DIR)
    if not images:
        raise RuntimeError("No images found in data/page1_pngs")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"📄 Images found: {len(images)}")
    print(f"⚡ Device: {device}")

    prompt_map = build_prompts()
    flat_labels, flat_prompts = flatten_prompts(prompt_map)

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    rows = []

    for i, img_path in enumerate(images, 1):

        img = load_image(img_path)
        ranked = classify_image(img, model, processor, flat_labels, flat_prompts, device)

        top1, top2 = ranked[0], ranked[1] if len(ranked) > 1 else ("", 0)

        pdf_name = img_path.stem + ".pdf"
        raw_pdf_path = RAW_PDF_DIR / pdf_name

        # Create category folder
        cat_dir = OUTPUT_CAT_DIR / top1[0]
        cat_dir.mkdir(parents=True, exist_ok=True)

        # Copy raw pdf into category folder
        if raw_pdf_path.exists():
            shutil.copy2(raw_pdf_path, cat_dir / raw_pdf_path.name)

        rows.append(
            {
                "file_name": img_path.name,
                "predicted_class": top1[0],
                "confidence": round(top1[1], 4),
                "second_best_class": top2[0],
                "second_best_confidence": round(top2[1], 4),
                "confidence_gap": round(top1[1] - top2[1], 4),
                "pdf_path": str(raw_pdf_path),
                "output_category_folder": str(cat_dir),
                "top_k_json": json.dumps(
                    [{"class": c, "prob": round(p, 4)} for c, p in ranked]
                ),
            }
        )

        if i % 10 == 0:
            print(f"Processed {i}/{len(images)}")

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n✅ Classification complete")
    print(f"📊 CSV saved to: {OUTPUT_CSV}")
    print(f"📁 PDFs organized into: {OUTPUT_CAT_DIR}")


if __name__ == "__main__":
    main()
