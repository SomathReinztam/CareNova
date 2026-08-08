"""Utilidades del servicio PdfInspector.

A diferencia de MinerU (que rasteriza el PDF y lo envía a un modelo VL en GPU),
pdf-inspector extrae el texto nativo del PDF en local, sin modelos ni OCR. Por
eso aquí las imágenes no salen del markdown del modelo: se extraen aparte con
PyMuPDF si el llamador las pide.
"""

import re
import urllib.parse
from pathlib import Path

# import fitz  # pymupdf
import pymupdf


def sanitize_name(name: str) -> str:
    """Sanea el nombre del archivo eliminando acentos, caracteres especiales y espacios."""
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


def save_embedded_images(
    pdf_path: Path,
    page_numbers: list[int],
    image_dir: Path,
    rel_prefix: str,
    label: str = "imagen",
    min_size: int = 32,
) -> dict[int, list[str]]:
    """Extrae las imágenes embebidas del PDF y las guarda en `image_dir`.

    Args:
        pdf_path: Ruta al PDF.
        page_numbers: Páginas 0-indexadas a recorrer, en orden de documento.
        image_dir: Carpeta destino de las imágenes.
        rel_prefix: Prefijo relativo usado en el enlace del markdown.
        label: Texto alt (y prefijo de nombre de archivo) del enlace markdown.
        min_size: Ancho/alto mínimo en píxeles; descarta iconos y separadores.

    Returns:
        Enlaces markdown `![label](rel/archivo)` agrupados por página 0-indexada.
    """
    links_by_page: dict[int, list[str]] = {}
    # Un mismo xref (logos, encabezados) se repite en muchas páginas: se guarda
    # una sola vez y las demás páginas reutilizan el enlace.
    links_by_xref: dict[int, str] = {}
    skipped_xrefs: set[int] = set()
    with pymupdf.open(pdf_path) as doc:
        for page_number in page_numbers:
            for xref, *_ in doc[page_number].get_images(full=True):
                if xref in skipped_xrefs:
                    continue
                link = links_by_xref.get(xref)
                if link is None:
                    info = doc.extract_image(xref)
                    if info["width"] < min_size or info["height"] < min_size:
                        skipped_xrefs.add(xref)
                        continue
                    fname = f"{label}_{len(links_by_xref) + 1:03d}.{info['ext']}"
                    (image_dir / fname).write_bytes(info["image"])
                    rel = f"{rel_prefix}/{fname}" if rel_prefix else fname
                    quoted_rel = urllib.parse.quote(rel, safe="/")
                    link = f"![{label}]({quoted_rel})"
                    links_by_xref[xref] = link
                links_by_page.setdefault(page_number, []).append(link)
    return links_by_page


def build_markdown(
    pages: list,
    page_markers: bool = False,
    ocr_placeholder: str = "",
    images_by_page: dict[int, list[str]] = None,
) -> str:
    """Une el markdown por página en un único documento.

    Args:
        pages: Objetos `PageMarkdown` devueltos por `extract_pages_markdown`.
        page_markers: Anteponer `[PAGINA n]` a cada bloque (n es 1-indexado).
        ocr_placeholder: Texto que sustituye a las páginas cuyo texto no es
                         confiable (`needs_ocr`). Admite `{page}` y `{reason}`.
                         Vacío = la página se omite.
        images_by_page: Enlaces markdown de imágenes por página 0-indexada; se
                        añaden al final del bloque de su página.

    Returns:
        El markdown completo.
    """
    images_by_page = images_by_page or {}
    blocks: list[str] = []

    for page in pages:
        human_page = page.page + 1

        if page.needs_ocr:
            if not ocr_placeholder:
                continue
            body = ocr_placeholder.format(page=human_page, reason=page.ocr_reason or "")
        else:
            body = page.markdown.strip()

        links = images_by_page.get(page.page, [])
        if links:
            body = "\n\n".join([body, *links]) if body else "\n\n".join(links)

        if not body:
            continue

        blocks.append(f"[PAGINA {human_page}]\n\n{body}" if page_markers else body)

    return "\n\n".join(blocks)
