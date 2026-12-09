"""Gestion des connexions PostgreSQL et enregistrement natif du type `pgvector`.

Ce module centralise l'ouverture de connexions synchrones `psycopg` vers la base
`nexus-rag-db` et garantit la disponibilité du type vectoriel `vector(384)`.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Optional

from pgvector.psycopg import register_vector
import psycopg

from src.backend.core.config import get_settings


def format_pgvector_literal(embedding: list[float]) -> str:
    """Convertit un vecteur de flottants en littéral textuel compatible PostgreSQL `vector`.

    Args:
        embedding: Vecteur dense d'embeddings représenté par une liste de flottants.

    Returns:
        Chaîne formatée `[v1,v2,...]` acceptée par un cast SQL `::vector`.

    Raises:
        ValueError: Si le vecteur fourni est vide.
    """
    if not embedding:
        raise ValueError("Le vecteur d'embedding ne peut pas être vide.")
    return "[" + ",".join(f"{float(coord):.8f}" for coord in embedding) + "]"


@contextmanager
def get_db_connection(
    database_url: Optional[str] = None,
    register_pgvector: bool = True,
) -> Iterator[psycopg.Connection]:
    """Ouvre une connexion PostgreSQL contextualisée avec fermeture automatique.

    Si `register_pgvector` est activé et que l'extension `vector` n'est pas encore
    enregistrée sur la base cible, l'extension est créée puis enregistrée avant
    de céder la connexion à l'appelant.

    Args:
        database_url: DSN PostgreSQL cible. Utilise `Settings.rag_database_url` si omis.
        register_pgvector: Indique s'il faut enregistrer les adaptateurs `pgvector`.

    Yields:
        Une connexion `psycopg.Connection` prête à exécuter des requêtes SQL.

    Raises:
        psycopg.Error: Si la connexion à PostgreSQL échoue.
    """
    settings = get_settings()
    dsn = database_url or settings.rag_database_url

    # Ouverture de la connexion avec fermeture garantie en sortie de contexte
    with psycopg.connect(dsn) as conn:
        if register_pgvector:
            try:
                register_vector(conn)
            except ValueError:
                # Si la base vient d'être créée sans script init.sql, on active l'extension vector
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                conn.commit()
                register_vector(conn)
        yield conn
