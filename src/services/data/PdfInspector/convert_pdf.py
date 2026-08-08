
from pathlib import Path

from .utils import sanitize_name, save_embedded_images, build_markdown
from src import settings

import pdf_inspector


def inspect_pdf(pdf_path: str | Path) -> dict:
    """Clasifica un PDF sin extraer texto (~10-50 ms).

    Sirve para decidir el motor de conversión: si el PDF es `text_based` y no
    tiene páginas que requieran OCR, este servicio basta; en caso contrario
    conviene enrutarlo al servicio de MinerU (ver src/services/Mineru/).

    Args:
        pdf_path: Ruta al archivo PDF.

    Returns:
        dict con `pdf_type`, `page_count`, `confidence`, `pages_needing_ocr`
        (1-indexado) y `needs_ocr` (True si alguna página lo requiere).
    """
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"No se encontró el PDF en la ruta: {pdf_path}")

    result = pdf_inspector.detect_pdf(str(pdf_path))
    return {
        "pdf_type": result.pdf_type,
        "page_count": result.page_count,
        "confidence": result.confidence,
        "pages_needing_ocr": list(result.pages_needing_ocr),
        "needs_ocr": bool(result.pages_needing_ocr) or result.has_encoding_issues,
    }


def convert_pdf(
    pdf_path: str | Path,
    output_base_dir: str | Path = None,
    pages: list[int] = None,
    page_markers: bool = False,
    extract_images: bool = False,
    placeholder: str = "imagen",
    ocr_placeholder: str = "[PAGINA {page}: texto no extraible, requiere OCR]",
) -> Path:
    """Convierte un archivo PDF de texto nativo a Markdown, sin GPU ni OCR.

    Equivalente local y rápido al servicio de MinerU: pdf-inspector extrae el
    texto embebido del PDF y lo formatea (títulos, listas, tablas, columnas).
    No interpreta imágenes ni páginas escaneadas; esas páginas se marcan con
    `ocr_placeholder` y deben convertirse con MinerU.

    Args:
        pdf_path: Ruta al archivo PDF.
        output_base_dir: Directorio base donde se guardará la carpeta procesada
                         del PDF. Por defecto es data/otros/.
        pages: Páginas 0-indexadas a convertir. None = el documento completo.
        page_markers: Anteponer `[PAGINA n]` a cada bloque para dar contexto al
                      agente (n es 1-indexado, como en el PDF original).
        extract_images: Extraer las imágenes embebidas del PDF a Imagenes/ y
                        enlazarlas al final del bloque de su página.
        placeholder: Texto alt (y prefijo de nombre de archivo) de las imágenes.
        ocr_placeholder: Texto que sustituye a las páginas sin texto confiable.
                         Admite `{page}` y `{reason}`; vacío = se omiten.

    Returns:
        Path: Ruta absoluta al archivo Markdown generado.
    """
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"No se encontró el PDF en la ruta: {pdf_path}")

    if output_base_dir is None:
        output_base_dir = settings.ROOT / "data" / "otros"
    else:
        output_base_dir = Path(output_base_dir).resolve()

    # Definir carpetas de salida utilizando nombres saneados
    stem = sanitize_name(pdf_path.stem)
    doc_dir = output_base_dir / stem
    doc_dir.mkdir(parents=True, exist_ok=True)

    out_md_path = doc_dir / f"{stem}.md"
    image_dir = doc_dir / "Imagenes"

    print(f"Iniciando conversión de '{pdf_path.name}'...")

    # Extracción local: markdown por página + metadatos de layout
    result = pdf_inspector.extract_pages_markdown(str(pdf_path), pages=pages)
    print(f"PDF procesado exitosamente ({len(result.pages)} páginas).")

    if result.pages_needing_ocr:
        print(
            f"⚠️  {len(result.pages_needing_ocr)} página(s) sin texto extraible "
            f"(requieren OCR/MinerU): {result.pages_needing_ocr}"
        )
    if result.is_complex:
        print(
            f"Layout complejo | tablas en {len(result.pages_with_tables)} página(s) "
            f"| columnas en {len(result.pages_with_columns)} página(s)"
        )

    # Imágenes embebidas (pdf-inspector solo devuelve texto)
    images_by_page = None
    if extract_images:
        image_dir.mkdir(parents=True, exist_ok=True)
        images_by_page = save_embedded_images(
            pdf_path,
            [page.page for page in result.pages],
            image_dir,
            image_dir.name,
            label=placeholder or "imagen",
        )
        total_images = len({link for links in images_by_page.values() for link in links})
        if total_images:
            print(f"Se han guardado {total_images} imágenes en {image_dir}/")

    # Unir resultados en formato Markdown
    md = build_markdown(
        result.pages,
        page_markers=page_markers,
        ocr_placeholder=ocr_placeholder,
        images_by_page=images_by_page,
    )

    # Escribir el Markdown final
    out_md_path.write_text(md, encoding="utf-8")
    print(f"✅ Conversión completa. Markdown guardado en: {out_md_path}")

    return out_md_path


if __name__ == "__main__":
    from src import settings

    # pdf_path = settings.ROOT.parent / "ParticipantArtifacts" / "dataset" / "textos" / "colorectal cancer" / "Your Follow-up Care after Colorectal Cancer.pdf"
    # pdf_path = settings.ROOT.parent / "ParticipantArtifacts" / "dataset" / "textos" / "colorectal cancer" / "The Role of Postoperative Surveillance in Colorectal Cancer.pdf"
    
    pdf_path = settings.ROOT.parent / "ParticipantArtifacts" / "dataset" / "textos" / "Appendicitis" / "REVISIÓN DE LA LITERATURA SOBRE LAAPENDICITIS AGUDA PEDIATRICA NO ESPECIFICADA EN EL PERI000 2000-2021.pdf"

    output_base_dir = settings.ROOT / "_docs" / "data" / "pdfinspector_example"
    output_base_dir.mkdir(parents=True, exist_ok=True)


    print(inspect_pdf(pdf_path))

    convert_pdf(
        pdf_path=pdf_path,
        output_base_dir=output_base_dir,
    )


"""
python3 -m src.services.data.PdfInspector.convert_pdf


"""
