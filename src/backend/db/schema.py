"""Définition DDL idempotente du schéma relationnel et vectoriel PostgreSQL (V2).

Ce module crée les 4 tables métier déterministes issues des CSV (`clients`,
`product_versions`, `sla_matrix`, `known_issues`) ainsi que la table hybride
`document_chunks` dotée des index HNSW (cosinus), GIN (plein texte français) et
B-Tree (filtrage strict de version produit `v2`/`v3`/`all`).
"""

from pgvector.psycopg import register_vector
import psycopg


# Scripts DDL ordonnés pour une création idempotente du schéma V2
SCHEMA_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS clients (
        client_id TEXT PRIMARY KEY,
        company_name TEXT NOT NULL,
        industry TEXT NOT NULL,
        contract_type TEXT NOT NULL,
        product_version TEXT NOT NULL,
        sla_tier TEXT NOT NULL,
        employees INTEGER NOT NULL,
        onboarding_date DATE NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS product_versions (
        version_id TEXT PRIMARY KEY,
        version_name TEXT UNIQUE NOT NULL,
        release_date DATE NOT NULL,
        status TEXT NOT NULL,
        lts BOOLEAN NOT NULL,
        breaking_changes BOOLEAN NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS sla_matrix (
        sla_tier TEXT NOT NULL,
        severity TEXT NOT NULL,
        first_response_hours DOUBLE PRECISION NOT NULL,
        resolution_target_hours DOUBLE PRECISION NOT NULL,
        escalation_hours DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (sla_tier, severity)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS known_issues (
        issue_id TEXT PRIMARY KEY,
        affected_versions TEXT[] NOT NULL,
        component TEXT NOT NULL,
        title TEXT NOT NULL,
        symptoms TEXT NOT NULL,
        workaround TEXT NOT NULL,
        fixed_in_version TEXT NOT NULL,
        severity TEXT NOT NULL,
        embedding vector(384) NOT NULL,
        fts_content tsvector GENERATED ALWAYS AS (
            to_tsvector(
                'french',
                coalesce(issue_id, '') || ' ' ||
                coalesce(component, '') || ' ' ||
                coalesce(title, '') || ' ' ||
                coalesce(symptoms, '')
            )
        ) STORED
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_known_issues_affected_versions_gin
        ON known_issues USING gin (affected_versions);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_known_issues_fts_gin
        ON known_issues USING gin (fts_content);
    """,
    """
    CREATE TABLE IF NOT EXISTS document_chunks (
        id SERIAL PRIMARY KEY,
        document_id TEXT NOT NULL,
        source_file TEXT NOT NULL,
        product_version TEXT NOT NULL CHECK (product_version IN ('v2', 'v3', 'all')),
        title TEXT NOT NULL,
        chunk_index INTEGER NOT NULL,
        content TEXT NOT NULL,
        embedding vector(384) NOT NULL,
        fts_content tsvector GENERATED ALWAYS AS (
            to_tsvector('french', coalesce(content, ''))
        ) STORED,
        UNIQUE (document_id, chunk_index)
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
        ON document_chunks USING hnsw (embedding vector_cosine_ops);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_document_chunks_fts_gin
        ON document_chunks USING gin (fts_content);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_document_chunks_product_version
        ON document_chunks (product_version);
    """,
)


def ensure_database_schema(conn: psycopg.Connection) -> None:
    """Crée de manière idempotente l'extension `pgvector`, les tables et les index V2.

    Args:
        conn: Connexion PostgreSQL active sur la base RAGOps.

    Returns:
        None.

    Raises:
        psycopg.Error: Si une instruction DDL échoue dans PostgreSQL.
    """
    # L'extension vector doit être validée avant l'enregistrement du type côté psycopg
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    conn.commit()
    register_vector(conn)

    # Création atomique de l'ensemble des tables et index V2
    for statement in SCHEMA_DDL_STATEMENTS:
        conn.execute(statement)
    conn.commit()
