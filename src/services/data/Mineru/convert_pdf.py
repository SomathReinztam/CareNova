
from pathlib import Path

from .utils import sanitize_name, pdf_to_images, save_page_figures
from .strip_base64 import convert_base64_images
from src import settings

from mineru_vl_utils import MinerUClient
from mineru_vl_utils.post_process import json2md



def convert_pdf(
    pdf_path: str | Path,
    output_base_dir: str | Path = None,
    dpi: int = 200,
    server_url: str = None,
    image_analysis: bool = False,
    concurrency: int = 64,
    keep_images: bool = False,
    placeholder: str = "[imagen]",
    no_figures: bool = False,
) -> Path:
    """Convierte un archivo PDF a Markdown y extrae sus imágenes.

    Args:
        pdf_path: Ruta al archivo PDF.
        output_base_dir: Directorio base donde se guardará la carpeta procesada del PDF.
                         Por defecto es ToMarkdown/proc_data/.
        dpi: Resolución para la rasterización de páginas.
        server_url: URL del servidor MinerU.
        image_analysis: Activar análisis de imágenes dentro de la página.
        concurrency: Páginas enviadas en paralelo al servidor.
        keep_images: Conservar imágenes en base64 dentro del markdown.
        placeholder: Texto alt para las imágenes extraídas de base64.
        no_figures: Si es True, no recorta gráficas/imágenes a archivos locales.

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

    # Resolver el servidor MinerU
    server = server_url

    # Definir carpetas de salida utilizando nombres saneados
    stem = sanitize_name(pdf_path.stem)
    doc_dir = output_base_dir / stem
    doc_dir.mkdir(parents=True, exist_ok=True)

    out_md_path = doc_dir / f"{stem}.md"
    image_dir = doc_dir / "Imagenes"

    print(f"Iniciando conversión de '{pdf_path.name}'...")
    print(f"Servidor: {server} | Concurrencia: {concurrency} | DPI: {dpi}")

    # Rasterizar páginas del PDF
    pages = pdf_to_images(pdf_path, dpi)
    print(f"PDF rasterizado exitosamente ({len(pages)} páginas).")

    # Cliente MinerU
    client = MinerUClient(
        backend="http-client",
        server_url=server,
        model_name=settings.MINERU_MODEL,
        image_analysis=image_analysis,
        max_concurrency=concurrency,
    )

    # Envío y obtención de resultados de forma paralela
    print("Enviando páginas al servidor GPU...")
    results = client.batch_two_step_extract(pages)
    print("Respuestas del servidor GPU recibidas con éxito.")

    # 1) Figuras (chart/image)
    if not no_figures:
        image_dir.mkdir(parents=True, exist_ok=True)
        total_figures = 0
        for page_image, result in zip(pages, results):
            total_figures += save_page_figures(
                result, page_image, image_dir, image_dir.name, total_figures + 1
            )
        if total_figures:
            print(f"Se han guardado {total_figures} figuras en {image_dir}/")


    # # Unir resultados en formato Markdown, anteponiendo el número de página
    # # original del PDF a cada bloque para dar contexto al agente.
    # md = "\n\n".join(
    #     f"[PAGINA {page_number}]\n\n{json2md(blocks)}"
    #     for page_number, blocks in enumerate(results, start=1)
    # )

    # Unir resultados en formato Markdown
    md = "\n\n".join(json2md(blocks) for blocks in results) 


    # 2) Procesar imágenes base64 embebidas
    if not keep_images:
        if placeholder:
            image_dir.mkdir(parents=True, exist_ok=True)
            md, n_base64 = convert_base64_images(
                md,
                placeholder=placeholder,
                image_dir=image_dir,
                rel_prefix=image_dir.name,
            )
            if n_base64:
                print(
                    f"Se han guardado {n_base64} imágenes base64 en {image_dir}/"
                )
        else:
            md, n_base64 = convert_base64_images(md)
            if n_base64:
                print(f"Se eliminaron {n_base64} imágenes base64 embebidas.")

    # Escribir el Markdown final
    out_md_path.write_text(md, encoding="utf-8")
    print(f"✅ Conversión completa. Markdown guardado en: {out_md_path}")

    return out_md_path



if __name__ == "__main__":
    from src import settings

    pdf_path = settings.ROOT / "_docs" / "mineru_example" / "geotecnico.pdf"
    output_base_dir = settings.ROOT / "_docs" / "mineru_example"
    server_url = f"http://{settings.AI_TEAM_SERVER_HOST}:8003"



    convert_pdf(
        pdf_path=pdf_path,
        output_base_dir=output_base_dir,
        server_url=server_url
    )



"""
python3 -m src.services.Mineru.convert_pdf


"""