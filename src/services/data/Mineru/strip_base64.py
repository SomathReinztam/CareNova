"""Procesa imágenes embebidas en base64 (data URIs) dentro de un Markdown.

Las figuras/fotos llegan como
    <img src="data:image/jpeg;base64,....">           (HTML)
    ![alt](data:image/png;base64,....)                (Markdown)
y el base64 ocupa muchísimo espacio. Este módulo puede:

  - ELIMINARLAS (o sustituirlas por un texto placeholder), o
  - GUARDARLAS como archivos en una carpeta y reemplazar el base64 por un enlace
    relativo ![placeholder](carpeta/imagen_001.jpg) — el .md queda pequeño y las
    imágenes se conservan en disco.
"""

import base64
import re
import urllib.parse
from pathlib import Path

# Extensión de archivo según el subtipo del data URI.
_EXT = {"jpeg": "jpg", "svg+xml": "svg"}

# Captura subtipo y datos base64, tanto en <img> HTML como en ![](...) Markdown.
# El base64 no contiene comillas ni ')', así que el cierre es inequívoco.
_HTML_IMG = re.compile(
    r'<img[^>]*\bsrc=["\']data:image/(?P<sub>[\w.+-]+);base64,(?P<data>[^"\']*)["\'][^>]*>',
    re.IGNORECASE,
)
_MD_IMG = re.compile(
    r"!\[[^\]]*\]\(\s*data:image/(?P<sub>[\w.+-]+);base64,(?P<data>[^)\s]*)\s*\)",
    re.IGNORECASE,
)


def convert_base64_images(
    md: str, placeholder: str = "", image_dir: Path = None, rel_prefix: str = ""
) -> tuple[str, int]:
    """Reemplaza las imágenes base64 del markdown.

    - image_dir=None  → cada imagen se sustituye por `placeholder` (texto;
      vacío = se elimina sin rastro).
    - image_dir=ruta  → cada imagen se decodifica y se guarda como archivo en
      esa carpeta, y se sustituye por un enlace ![placeholder](rel_prefix/archivo).

    Devuelve (markdown, nº de imágenes).
    """
    if image_dir is not None:
        image_dir = Path(image_dir)
        image_dir.mkdir(parents=True, exist_ok=True)

    count = 0

    def replace(match: re.Match) -> str:
        nonlocal count
        count += 1
        if image_dir is None:
            return placeholder
        sub = match.group("sub").lower()
        ext = _EXT.get(sub, sub)
        data = re.sub(r"\s+", "", match.group("data"))
        fname = f"imagen_{count:03d}.{ext}"
        try:
            (image_dir / fname).write_bytes(base64.b64decode(data))
        except Exception:
            return placeholder  # base64 inválido → cae a placeholder / borrado
        rel = f"{rel_prefix}/{fname}" if rel_prefix else fname
        quoted_rel = urllib.parse.quote(rel, safe="/")
        return f"![{placeholder or 'imagen'}]({quoted_rel})"

    md = _HTML_IMG.sub(replace, md)
    md = _MD_IMG.sub(replace, md)
    return md, count


def strip_base64_images(md: str, placeholder: str = "") -> tuple[str, int]:
    """Compat: elimina (o sustituye por texto) las imágenes base64, sin guardarlas."""
    return convert_base64_images(md, placeholder=placeholder)

