import argparse
import os
import sys
import urllib.parse
from pathlib import Path

import fitz  # pymupdf
from dotenv import load_dotenv
from PIL import Image

from mineru_vl_utils import MinerUClient
from mineru_vl_utils.post_process import json2md

from src import settings

from .strip_base64 import convert_base64_images
from src import settings


MODEL = "MinerU2.5-Pro"
FIGURE_TYPES = {"image", "chart"}


def sanitize_name(name: str) -> str:
    """Sanea el nombre del archivo eliminando acentos, caracteres especiales y espacios."""
    import re

    # Reemplazar acentos y tildes comunes
    a_repl = {
        "á": "a",
        "é": "e",
        "í": "i",
        "ó": "o",
        "ú": "u",
        "ñ": "n",
        "Á": "A",
        "É": "E",
        "Í": "I",
        "Ó": "O",
        "Ú": "U",
        "Ñ": "N",
    }
    for k, v in a_repl.items():
        name = name.replace(k, v)

    # Reemplazar caracteres no alfanuméricos por guion bajo
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", name)
    # Reemplazar múltiples guiones bajos consecutivos por uno solo
    clean = re.sub(r"_+", "_", clean)
    return clean.strip("_")


def pdf_to_images(pdf_path: Path, dpi: int) -> list[Image.Image]:
    """Rasteriza cada página del PDF a una imagen RGB."""
    pages = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    return pages


def save_page_figures(
    result: list,
    page_image: Image.Image,
    image_dir: Path,
    rel_prefix: str,
    first_index: int,
    label: str = "figura",
) -> int:
    """Recorta los bloques chart/image de una página, los guarda como PNG y deja
    en su `content` una referencia ![label](rel/archivo). Devuelve cuántos guardó.
    """
    width, height = page_image.size
    saved = 0
    for block in result:
        if block.get("type") not in FIGURE_TYPES:
            continue
        x1, y1, x2, y2 = block["bbox"]
        box = (int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height))
        crop = page_image.crop(box)
        if crop.width < 1 or crop.height < 1:
            continue
        fname = f"figura_{first_index + saved:03d}.png"
        crop.save(image_dir / fname)
        rel = f"{rel_prefix}/{fname}" if rel_prefix else fname
        quoted_rel = urllib.parse.quote(rel, safe="/")
        block["content"] = f"![{label}]({quoted_rel})"
        saved += 1
    return saved
