"""Convierte un PDF a Markdown usando la API oficial hospedada de MinerU (mineru.net).

Alternativa al servidor GPU propio (backend vLLM). Aquí el cómputo ocurre en la
nube de MinerU: subimos el PDF, la plataforma lo procesa y descargamos un .zip con
el Markdown y sus imágenes. No requiere GPU local ni rasterizar páginas.

Flujo de la API v4 (https://mineru.net/apiManage/docs):
    1. POST /api/v4/file-urls/batch  -> devuelve batch_id + URL(s) de subida firmadas.
    2. PUT  <url firmada> con los bytes del PDF (sin cabecera Content-Type).
    3. GET  /api/v4/extract-results/batch/{batch_id}  -> sondear hasta state=done.
    4. Descargar el `full_zip_url` y extraer el .md + imágenes.

Expone `convert_pdf_cloud(...)`, que devuelve la misma salida que el flujo vLLM:
un Path al archivo `<stem>.md` con las imágenes en la subcarpeta `Imagenes/`.
"""

from __future__ import annotations

import io
import time
import urllib.parse
import zipfile
from pathlib import Path

import httpx

from src import settings
from src.logging_config import get_logger
from . import conf

logger = get_logger(module_name="mineru_cloud", DIR="ToMarkdown")

# Extensiones que consideramos imágenes dentro del .zip de resultados.
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg"}
# Nombre de la carpeta local de imágenes (igual que el flujo vLLM).
_IMAGE_DIR_NAME = "Imagenes"

# Errores de red transitorios que justifican reintentar (una conexión nueva
# suele recuperarse de un estancamiento hacia el OSS de mineru.net).
_TRANSIENT_ERRORS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
    httpx.PoolTimeout,
)


def _retry(what: str, fn):
    """Ejecuta `fn` reintentando ante errores de red transitorios, con backoff.

    Corre en un hilo (asyncio.to_thread), así que time.sleep no bloquea el loop.
    """
    attempts = max(1, conf.MINERU_CLOUD_MAX_RETRIES)
    delay = max(0.0, conf.MINERU_CLOUD_RETRY_BACKOFF)
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except _TRANSIENT_ERRORS as e:
            if attempt >= attempts:
                logger.error(f"{what}: agotados {attempts} intentos ({type(e).__name__}: {e}).")
                raise
            logger.warning(
                f"{what}: intento {attempt}/{attempts} falló "
                f"({type(e).__name__}: {e}); reintentando en {delay:.0f}s…"
            )
            time.sleep(delay)
            delay *= 2


def _sanitize_name(name: str) -> str:
    """Sanea el nombre del archivo (reutiliza la lógica del flujo vLLM)."""
    from .utils import sanitize_name

    return sanitize_name(name)


def _headers() -> dict:
    if not conf.MINERU_CLOUD_TOKEN:
        raise RuntimeError(
            "MINERU_PROVIDER=cloud pero falta MINERU_CLOUD_TOKEN. "
            "Genera un token en https://mineru.net/apiManage y ponlo en el .env."
        )
    return {
        "Authorization": f"Bearer {conf.MINERU_CLOUD_TOKEN}",
        "Content-Type": "application/json",
    }


def _request_upload_url(
    client: httpx.Client,
    file_name: str,
    *,
    model_version: str,
    language: str,
    enable_formula: bool,
    enable_table: bool,
    is_ocr: bool,
    page_ranges: str | None,
) -> tuple[str, str]:
    """Paso 1: pide batch_id + URL de subida firmada para un único archivo."""
    file_entry: dict = {"name": file_name, "is_ocr": is_ocr}
    if page_ranges:
        file_entry["page_ranges"] = page_ranges

    body = {
        "files": [file_entry],
        "model_version": model_version,
        "language": language,
        "enable_formula": enable_formula,
        "enable_table": enable_table,
    }

    url = f"{conf.MINERU_CLOUD_BASE_URL}/api/v4/file-urls/batch"
    resp = client.post(url, json=body, headers=_headers())
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") not in (0, "0"):
        raise RuntimeError(f"MinerU cloud rechazó la solicitud: {payload}")

    data = payload["data"]
    file_urls = data.get("file_urls") or []
    if not file_urls:
        raise RuntimeError(f"MinerU cloud no devolvió URL de subida: {payload}")
    return data["batch_id"], file_urls[0]


def _maybe_compress(pdf_path: Path) -> Path:
    """Reduce el PDF antes de subirlo si supera el umbral de tamaño.

    Los PDFs grandes suelen ser escaneos a alta resolución que no terminan de
    subir al OSS de mineru.net. Se rasteriza cada página a `COMPRESS_DPI` (JPEG),
    lo que baja el tamaño drásticamente conservando legibilidad para la extracción.
    Devuelve la ruta a subir (comprimida u original). Nunca rompe el pipeline:
    ante cualquier fallo, cae al PDF original.
    """
    threshold = conf.MINERU_CLOUD_MAX_UPLOAD_MB
    size_mb = pdf_path.stat().st_size / (1024 * 1024)
    if threshold <= 0 or size_mb <= threshold:
        return pdf_path

    try:
        import pymupdf as fitz
    except Exception as e:
        logger.warning(f"No se pudo importar pymupdf para comprimir ({e}); se sube el original.")
        return pdf_path

    dpi = conf.MINERU_CLOUD_COMPRESS_DPI
    quality = conf.MINERU_CLOUD_COMPRESS_QUALITY
    out_path = pdf_path.with_name(f"{pdf_path.stem}_min.pdf")
    logger.info(
        f"{pdf_path.name} pesa {size_mb:.1f} MB (> {threshold:.0f} MB); "
        f"comprimiendo a {dpi} DPI antes de subir…"
    )
    try:
        src = fitz.open(pdf_path)
        out = fitz.open()
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        for page in src:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = pix.tobytes("jpeg", jpg_quality=quality)
            new_page = out.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(page.rect, stream=img)
        out.save(out_path, deflate=True, garbage=4)
        out.close()
        src.close()
    except Exception as e:
        logger.warning(f"Falló la compresión de {pdf_path.name} ({e}); se sube el original.")
        return pdf_path

    new_mb = out_path.stat().st_size / (1024 * 1024)
    if new_mb >= size_mb:
        logger.info(
            f"La compresión no redujo el tamaño ({new_mb:.1f} MB ≥ {size_mb:.1f} MB); "
            f"se sube el original."
        )
        return pdf_path
    logger.info(f"Comprimido: {size_mb:.1f} MB → {new_mb:.1f} MB ({pdf_path.name}).")
    return out_path


def _upload_file(client: httpx.Client, upload_url: str, pdf_path: Path) -> None:
    """Paso 2: sube el PDF a la URL firmada (PUT, sin Content-Type)."""
    data = pdf_path.read_bytes()
    size_mb = len(data) / (1024 * 1024)
    host = urllib.parse.urlparse(upload_url).hostname
    logger.info(f"Subiendo {pdf_path.name} ({size_mb:.1f} MB) a {host}…")
    # OSS rechaza el Content-Type que httpx pondría por defecto: lo forzamos vacío.
    # Al enviar bytes, httpx fija Content-Length solo (sin transfer-encoding chunked).
    resp = client.put(upload_url, content=data, headers={"Content-Type": ""})
    resp.raise_for_status()


def _poll_batch(client: httpx.Client, batch_id: str, file_name: str) -> str:
    """Paso 3: sondea hasta que el archivo esté 'done'. Devuelve full_zip_url."""
    url = f"{conf.MINERU_CLOUD_BASE_URL}/api/v4/extract-results/batch/{batch_id}"
    interval = max(1, conf.MINERU_CLOUD_POLL_INTERVAL)
    deadline = time.monotonic() + conf.MINERU_CLOUD_POLL_TIMEOUT

    last_state = None
    while True:
        resp = _retry(f"sondeo de {file_name}",
                      lambda: client.get(url, headers=_headers()))
        resp.raise_for_status()
        payload = resp.json()
        results = (payload.get("data") or {}).get("extract_result") or []
        # Con un solo archivo por lote, tomamos el primero (o el que coincida).
        result = next(
            (r for r in results if r.get("file_name") == file_name),
            results[0] if results else None,
        )
        if result:
            state = result.get("state")
            if state != last_state:
                logger.info(f"MinerU cloud estado='{state}' ({file_name})")
                last_state = state
            if state == "done":
                zip_url = result.get("full_zip_url")
                if not zip_url:
                    raise RuntimeError(f"Estado 'done' sin full_zip_url: {result}")
                return zip_url
            if state == "failed":
                raise RuntimeError(
                    f"MinerU cloud falló procesando '{file_name}': "
                    f"{result.get('err_msg') or 'sin detalle'}"
                )

        if time.monotonic() > deadline:
            raise TimeoutError(
                f"MinerU cloud no terminó en {conf.MINERU_CLOUD_POLL_TIMEOUT}s "
                f"(último estado: {last_state})."
            )
        time.sleep(interval)


def _extract_zip_to_markdown(
    client: httpx.Client,
    zip_url: str,
    out_md_path: Path,
    image_dir: Path,
) -> Path:
    """Paso 4: descarga el .zip, escribe el .md y vuelca las imágenes a Imagenes/.

    Reescribe las rutas de imagen del markdown (p. ej. `images/x.jpg`) para que
    apunten a la carpeta local `Imagenes/`, manteniendo la convención del proyecto.
    """
    resp = _retry("descarga del zip de resultados", lambda: client.get(zip_url))
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()

        # Elegir el markdown: preferimos 'full.md'; si no, el primer *.md.
        md_names = [n for n in names if n.lower().endswith(".md")]
        if not md_names:
            raise RuntimeError(f"El .zip de MinerU no contiene ningún .md: {names}")
        md_name = next(
            (n for n in md_names if Path(n).name.lower() == "full.md"), md_names[0]
        )
        md_text = zf.read(md_name).decode("utf-8")

        # Extraer imágenes a Imagenes/ y mapear su ruta en el zip -> ruta local.
        image_members = [
            n for n in names if Path(n).suffix.lower() in _IMAGE_EXTS
        ]
        path_map: dict[str, str] = {}
        if image_members:
            image_dir.mkdir(parents=True, exist_ok=True)
        for member in image_members:
            base = Path(member).name
            (image_dir / base).write_bytes(zf.read(member))
            local_rel = f"{image_dir.name}/{base}"
            path_map[member] = urllib.parse.quote(local_rel, safe="/")

    # Reescribir las referencias del markdown al nuevo prefijo de carpeta.
    # Ordenamos por longitud descendente para no romper subcadenas.
    for zip_path in sorted(path_map, key=len, reverse=True):
        md_text = md_text.replace(zip_path, path_map[zip_path])

    out_md_path.write_text(md_text, encoding="utf-8")
    if path_map:
        logger.info(f"Se guardaron {len(path_map)} imágenes en {image_dir}/")
    return out_md_path


def convert_pdf_cloud(
    pdf_path: str | Path,
    output_base_dir: str | Path | None = None,
    *,
    model_version: str | None = None,
    language: str | None = None,
    enable_formula: bool = True,
    enable_table: bool = True,
    is_ocr: bool = False,
    page_ranges: str | None = None,
) -> Path:
    """Convierte un PDF a Markdown usando la API hospedada de mineru.net.

    Devuelve un Path al `<stem>.md` (imágenes en la subcarpeta `Imagenes/`),
    con la misma estructura de salida que el flujo vLLM para no afectar al
    resto del pipeline (MinIO, validadores, informe).
    """
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"No se encontró el PDF en la ruta: {pdf_path}")

    if output_base_dir is None:
        output_base_dir = settings.ROOT / "data" / "otros"
    else:
        output_base_dir = Path(output_base_dir).resolve()

    model_version = model_version or conf.MINERU_CLOUD_MODEL
    language = language or conf.MINERU_CLOUD_LANGUAGE

    stem = _sanitize_name(pdf_path.stem)
    doc_dir = output_base_dir / stem
    doc_dir.mkdir(parents=True, exist_ok=True)
    out_md_path = doc_dir / f"{stem}.md"
    image_dir = doc_dir / _IMAGE_DIR_NAME

    logger.info(f"Iniciando conversión (cloud) de '{pdf_path.name}'...")
    logger.info(
        f"mineru.net | modelo={model_version} | idioma={language} | "
        f"formula={enable_formula} tabla={enable_table} ocr={is_ocr}"
    )

    # timeout configurable: la subida al OSS de mineru.net puede ser lenta según red.
    rw = conf.MINERU_CLOUD_RW_TIMEOUT
    timeout = httpx.Timeout(
        connect=conf.MINERU_CLOUD_CONNECT_TIMEOUT, read=rw, write=rw,
        pool=conf.MINERU_CLOUD_CONNECT_TIMEOUT)
    with httpx.Client(timeout=timeout) as client:
        batch_id, upload_url = _retry(
            f"creación de lote para {pdf_path.name}",
            lambda: _request_upload_url(
                client,
                pdf_path.name,
                model_version=model_version,
                language=language,
                enable_formula=enable_formula,
                enable_table=enable_table,
                is_ocr=is_ocr,
                page_ranges=page_ranges,
            ),
        )
        logger.info(f"Lote creado en MinerU cloud (batch_id={batch_id}). Subiendo PDF...")
        upload_path = _maybe_compress(pdf_path)
        _retry(f"subida de {pdf_path.name}",
               lambda: _upload_file(client, upload_url, upload_path))
        logger.info("PDF subido. Esperando el procesamiento en la nube...")
        zip_url = _poll_batch(client, batch_id, pdf_path.name)
        logger.info("Procesamiento terminado. Descargando resultados...")
        _extract_zip_to_markdown(client, zip_url, out_md_path, image_dir)

    logger.info(f"✅ Conversión (cloud) completa. Markdown guardado en: {out_md_path}")
    return out_md_path



if __name__ == "__main__":
    from src import settings

    # pdf_path = settings.ROOT.parent / "ParticipantArtifacts" / "dataset" / "textos" / "colorectal cancer" / "Your Follow-up Care after Colorectal Cancer.pdf"
    # pdf_path = settings.ROOT.parent / "ParticipantArtifacts" / "dataset" / "textos" / "colorectal cancer" / "The Role of Postoperative Surveillance in Colorectal Cancer.pdf"
    
    pdf_path = settings.ROOT.parent / "ParticipantArtifacts" / "dataset" / "textos" / "Appendicitis" / "REVISIÓN DE LA LITERATURA SOBRE LAAPENDICITIS AGUDA PEDIATRICA NO ESPECIFICADA EN EL PERI000 2000-2021.pdf"

    output_base_dir = settings.ROOT / "_docs" / "data" / "mineru_cloud_example"
    output_base_dir.mkdir(parents=True, exist_ok=True)

    convert_pdf_cloud(
        pdf_path=pdf_path,
        output_base_dir=output_base_dir
    )

"""
python3 -m src.services.data.Mineru.convert_pdf_cloud


"""