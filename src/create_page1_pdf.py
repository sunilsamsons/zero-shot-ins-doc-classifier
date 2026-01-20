from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import shutil

import pandas as pd
from tqdm import tqdm
from PIL import Image

from .config import Config


def guess_label_from_parent(pdf_path: Path) -> str:
    """
    If your PDFs are inside folders like:
      data/pdfs/fnol/*.pdf
      data/pdfs/claim/*.pdf
    this returns fnol / claim.
    If everything is directly under data/pdfs/, it returns 'unknown'.
    """
    parent = pdf_path.parent.name
    if parent.lower() in {"pdfs", "raw_pdfs"}:
        return "unknown"
    return parent


def render_first_page(pdf_path: Path, out_png: Path, dpi: int = 200):
    import fitz  # PyMuPDF

    doc = fitz.open(str(pdf_path))
    page = doc.load_page(0)  # first page

    zoom = dpi / 72
    mat = fitz.Matrix(zoom, zoom)

    pix = page.get_pixmap(matrix=mat, alpha=False)
    pix.save(str(out_png))
    doc.close()



def prepare_local_pdfs(cfg: Config):
    random.seed(cfg.seed)

    cfg.data_dir.mkdir(exist_ok=True)
    cfg.page1_img_dir.mkdir(parents=True, exist_ok=True)
    cfg.raw_pdf_dir.mkdir(parents=True, exist_ok=True)

    pdf_root = cfg.data_dir / "pdfs"
    if not pdf_root.exists():
        raise RuntimeError(f"PDF folder not found: {pdf_root}. Create it and put PDFs inside.")

    pdf_paths = [p for p in pdf_root.rglob("*.pdf") if p.is_file()]
    if not pdf_paths:
        raise RuntimeError(f"No PDFs found under {pdf_root}")

    random.shuffle(pdf_paths)
    pdf_paths = pdf_paths[: cfg.n_docs]

    rows = []
    for i, pdf_path in tqdm(list(enumerate(pdf_paths)), desc="Preparing PDFs (page1 render)"):
        label = guess_label_from_parent(pdf_path)

        base = f"{i:04d}_{label}_{pdf_path.stem}"
        png_path = cfg.page1_img_dir / f"{base}.png"
        out_pdf_path = cfg.raw_pdf_dir / f"{base}.pdf"

        # copy pdf to raw_pdfs (so later we can "paste into cluster folders")
        if not out_pdf_path.exists():
            shutil.copy2(pdf_path, out_pdf_path)

        # render first page
        if not png_path.exists():
            render_first_page(out_pdf_path, png_path, dpi=200)

        rows.append(
            {
                "doc_type": label,          # 'unknown' if no folder labels exist
                "pdf_path": str(out_pdf_path),
                "page1_png": str(png_path),
                "source_path": str(pdf_path),
            }
        )

    pd.DataFrame(rows).to_csv(cfg.meta_csv, index=False)
    print(f"✅ Prepared {len(rows)} PDFs")
    print(f"✅ meta.csv -> {cfg.meta_csv}")
    print(f"✅ page1 PNGs -> {cfg.page1_img_dir}")
    print(f"✅ copied PDFs -> {cfg.raw_pdf_dir}")


if __name__ == "__main__":
    prepare_local_pdfs(Config())
