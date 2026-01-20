from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    n_docs: int = 500
    seed: int = 42

    data_dir: Path = Path("data")
    raw_pdf_dir: Path = Path("data/raw_pdfs")
    page1_img_dir: Path = Path("data/page1_pngs")

    outputs_dir: Path = Path("outputs")

    meta_csv: Path = Path("data/meta.csv")

    device: str = "auto"  # "auto" | "cpu" | "cuda"
