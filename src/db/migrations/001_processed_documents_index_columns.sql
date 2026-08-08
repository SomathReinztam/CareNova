-- Migración 001: alinear carenova_processed_documents con el modelo ORM.
--
-- Contexto: el pipeline crea tablas con create_all (sin alembic), y create_all
-- NO altera tablas ya existentes. El refactor de contabilidad de indexación
-- (lightrag_* -> index_*) cambió las columnas del modelo ProcessedDocument, pero
-- la tabla real quedó con el esquema viejo. Eso rompía cualquier query al modelo
-- (build_tree.py, servicios de Lightrag, etc.).
--
-- Qué hace:
--   1. Añade las 5 columnas index_* (contabilidad del LLM/embeddings del grafo).
--   2. Elimina lightrag_track_id / lightrag_full_doc_id: obsoletas y verificadas
--      vacías (0/105 filas con datos). La referencia a LightRAG (chunk_id/track_id)
--      ahora vive en carenova_document_chunks.
--
-- Todas las columnas nuevas son nullable: no rompe las 105 filas existentes.
-- Idempotente (IF [NOT] EXISTS) y transaccional: reejecutar no daña nada.

BEGIN;

ALTER TABLE carenova_processed_documents
    ADD COLUMN IF NOT EXISTS index_model         VARCHAR(128),
    ADD COLUMN IF NOT EXISTS index_input_tokens  INTEGER,
    ADD COLUMN IF NOT EXISTS index_output_tokens INTEGER,
    ADD COLUMN IF NOT EXISTS index_embed_model   VARCHAR(128),
    ADD COLUMN IF NOT EXISTS index_embed_tokens  INTEGER;

ALTER TABLE carenova_processed_documents
    DROP COLUMN IF EXISTS lightrag_track_id,
    DROP COLUMN IF EXISTS lightrag_full_doc_id;

COMMIT;
