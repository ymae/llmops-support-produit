"""Définition DDL idempotente du schéma relationnel PostgreSQL (V2).

Ce module crée les 4 tables métier déterministes issues des CSV (`clients`,
`product_versions`, `sla_matrix`, `known_issues`) dans PostgreSQL 16 standard,
avec stockage des vecteurs `known_issues` en `DOUBLE PRECISION[]`, colonne
plein-texte générée `tsvector` et index GIN associés.
"""

import psycopg


# Scripts DDL ordonnés pour une création idempotente du schéma relationnel V2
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
        embedding DOUBLE PRECISION[] NOT NULL,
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
)


def ensure_database_schema(conn: psycopg.Connection) -> None:
    """Crée de manière idempotente les tables métier et les index GIN dans PostgreSQL.

    Args:
        conn: Connexion PostgreSQL active sur la base de métadonnées V2.

    Returns:
        None.

    Raises:
        psycopg.Error: Si une instruction DDL échoue dans PostgreSQL.
    """
    # Création atomique de l'ensemble des tables et index GIN
    for statement in SCHEMA_DDL_STATEMENTS:
        conn.execute(statement)
    conn.commit()
