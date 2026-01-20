## Synthetic Insurance Document Clustering Demo (DiT+ HDBSCAN)

## How to Contribute:

### 1) Install
```bash
python3 -m venv .venv (macOS)
or
py -3.10 -m venv .venv (Windows)
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

---
Here’s a clean, professional **README.md** you can directly drop into your repo for the SigLIP document classification module.

I’ve written it in a way that fits well for **engineering + product + demo** audiences.

---

# 📄 SigLIP-based Document Image Classification (Zero-Shot)

This module uses **Google’s SigLIP vision–language model** to perform **zero-shot classification of insurance document images**, focusing on **page-1 document triage**.

It enables automatic routing of documents such as FNOL forms, policies, medical reports, invoices, police reports, and correspondence — **without any labeled training data.**

---

## 🚀 Key Features

* ✅ Zero-shot document image classification (no training required)
* ✅ Fully open-source model (Apache-2.0)
* ✅ Local / on-prem inference (no external APIs)
* ✅ Designed for scanned insurance documents
* ✅ Batch processing with structured CSV output
* ✅ Confidence scores + ambiguity detection
* ✅ Easy to extend with new document types

---

## 🧠 Model Details

* **Model:** `google/siglip-so400m-patch14-384`
* **Architecture:** Vision–Language Encoder (SigLIP)
* **License:** Apache License 2.0 (Open Source)
* **Inference:** Fully local inference (CPU/GPU supported)

SigLIP embeds both images and text into a shared semantic space, allowing document classification by comparing an image against a list of natural-language document descriptions.

---

## 🎯 Supported Document Categories

The current prompt set is tailored for insurance workflows:

* First Notice of Loss (FNOL) / Claim Intimation
* Policy Document / Coverage Extract
* Adjuster / Claims Handler Notes
* Police Report / FIR / Accident Report
* Medical Reports / Discharge Summary
* Medical Bills & Invoices
* Surveyor / Loss Assessor Report
* Repair Estimate / Garage Quotation
* Demand Letter (Claimant / Attorney)
* Email & Written Correspondence

These can be freely modified or extended.

---

## 🏗 Architecture

```
PDF → Page-1 Image
        ↓
     SigLIP
(Image ↔ Text Similarity)
        ↓
Zero-shot classification
        ↓
Top-K classes + confidence
        ↓
Structured CSV output
```

---

## 📦 Installation

```bash
pip install torch transformers pillow pandas
```

Optional (GPU):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## ▶️ Usage

### Batch classify a folder of page-1 images

```bash
python siglip_doc_classifier_to_csv.py \
  --input page1_images \
  --out insurance_doc_results.csv
```

### Arguments

| Argument | Description                                                   |
| -------- | ------------------------------------------------------------- |
| --input  | Folder containing page-1 document images                      |
| --out    | Output CSV file                                               |
| --model  | SigLIP checkpoint (default: google/siglip-so400m-patch14-384) |
| --device | auto / cpu / cuda                                             |
| --topk   | Number of top predictions to store                            |

---

## 📊 Output Format (CSV)

Each document produces a structured row:

* `file_name`
* `file_path`
* `predicted_class`
* `confidence`
* `second_best_class`
* `second_best_confidence`
* `confidence_gap`
* `top_k_json` (full ranked results)

Example:

| file_name   | predicted_class      | confidence | second_best_class | confidence_gap |
| ----------- | -------------------- | ---------- | ----------------- | -------------- |
| doc_014.png | medical_bill_invoice | 0.77       | medical_report    | 0.18           |

This makes the output directly usable in **Excel, Power BI, Databricks, or audit pipelines.**

---

## ⚠️ Important Design Notes

* This is **zero-shot semantic classification**, not OCR-based.
* Works best for **high-level document families**, not fine internal subtypes.
* For unknown document types, pair this with:

  * SigLIP or DINOv2 embeddings
  * UMAP → HDBSCAN clustering
* Always use **confidence thresholds** before auto-routing.

Recommended auto-routing rule:

```
top1_confidence > 0.65  
AND  
(top1 − top2) > 0.15
```

Else → route to “Unknown / Review”.

---

## 🔍 Typical Use Cases

* Claim document triage
* Pre-OCR document routing
* Workflow automation
* Reserve escalation signals
* Litigation risk surfacing
* Incoming document normalization

---

## 🧩 How to Extend

* Add new document types in `build_prompts()`
* Add 2–4 natural language prompt variants per class
* Keep classes **high-level and non-overlapping**
* Use clustering to discover new families

---

## 📌 Roadmap Ideas

* Combine SigLIP routing + unsupervised clustering
* Add automatic cluster discovery
* Integrate OCR signals for hybrid classification
* Build a review dashboard
* Fine-tune on internal datasets if labels emerge

---

## 📜 License

This project uses **SigLIP under Apache-2.0**, allowing commercial and internal enterprise use.

---