-- Migración 002: columnas de resumen (rollup) en colecciones y documentos.
--
-- Contexto: el pipeline crea tablas con create_all (sin alembic), y create_all
-- NO altera tablas ya existentes. Se añade el resumen a nivel de DOCUMENTO
-- (rollup de los resúmenes de sus DocumentTreeNode) y a nivel de COLECCIÓN
-- (rollup de los resúmenes de sus documentos), replicando el patrón que ya usa
-- carenova_document_tree_nodes.summary.
--
-- Qué hace:
--   1. carenova_processed_documents: añade summary + summary_model +
--      summary_input_tokens + summary_output_tokens + summary_error.
--      (El modelo ORM ya tenía estas columnas declaradas — antes comentadas.)
--   2. carenova_collections: las mismas 5 columnas. Ojo: la colección ya tiene
--      `description` (la escribe el usuario); `summary` es lo generado por el LLM.
--
-- Todas las columnas nuevas son nullable: no rompe filas existentes.
-- Idempotente (IF NOT EXISTS) y transaccional: reejecutar no daña nada.

BEGIN;

ALTER TABLE carenova_processed_documents
    ADD COLUMN IF NOT EXISTS summary               TEXT,
    ADD COLUMN IF NOT EXISTS summary_model         VARCHAR(128),
    ADD COLUMN IF NOT EXISTS summary_input_tokens  INTEGER,
    ADD COLUMN IF NOT EXISTS summary_output_tokens INTEGER,
    ADD COLUMN IF NOT EXISTS summary_error         TEXT;

ALTER TABLE carenova_collections
    ADD COLUMN IF NOT EXISTS summary               TEXT,
    ADD COLUMN IF NOT EXISTS summary_model         VARCHAR(128),
    ADD COLUMN IF NOT EXISTS summary_input_tokens  INTEGER,
    ADD COLUMN IF NOT EXISTS summary_output_tokens INTEGER,
    ADD COLUMN IF NOT EXISTS summary_error         TEXT;

COMMIT;
