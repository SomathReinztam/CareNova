"""Utilidades del servicio de MinIO: saneo de nombres y hashing de archivos."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


def sanitize_name(name: str) -> str:
    """Sanea el nombre del archivo eliminando acentos, caracteres especiales y espacios.

    Misma lógica que src/services/data/Lightrag/lightrag_helper.py para que el
    nombre saneado sea consistente en todo el pipeline (MinIO, carpetas, .md).
    """
    a_repl = {
        "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ñ": "n",
        "Á": "A", "É": "E", "Í": "I", "Ó": "O", "Ú": "U", "Ñ": "N",
    }
    for k, v in a_repl.items():
        name = name.replace(k, v)

    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", name)
    clean = re.sub(r"_+", "_", clean)
    return clean.strip("_")


def sha256_and_size(data: bytes) -> tuple[str, int]:
    """Devuelve (checksum sha256 en hex, tamaño en bytes) de un blob."""
    return hashlib.sha256(data).hexdigest(), len(data)


def read_pdf_bytes(pdf_path: str | Path) -> bytes:
    """Lee un PDF de disco validando que exista y no esté vacío."""
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"No se encontró el PDF en la ruta: {pdf_path}")
    data = pdf_path.read_bytes()
    if not data:
        raise ValueError(f"El PDF está vacío: {pdf_path}")
    return data
