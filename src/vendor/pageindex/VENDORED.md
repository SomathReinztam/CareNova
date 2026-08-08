# PageIndex (vendorizado)

Copia embebida del paquete `pageindex` de [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex),
licencia MIT (ver `LICENSE`). Se incluye dentro de CareNova para que baste con
clonar **este** repo: no hay que clonar PageIndex por separado.

Lo usa `src/services/data/PageIndex/build_tree.py` (solo la ruta de Markdown:
`page_index_md.md_to_tree`). El subpaquete `flash/` (parser de PDF) se incluye
porque `__init__.py` lo referencia de forma perezosa, pero CareNova no lo usa.

Para actualizar: reemplazar esta carpeta por una versión nueva del paquete
`pageindex/` upstream, conservando este archivo y `LICENSE`.
