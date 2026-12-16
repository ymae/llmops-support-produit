"""Gestion des connexions PostgreSQL pour les métadonnées métier (Nexus Platform V2).

Ce module centralise l'ouverture de connexions synchrones `psycopg` vers la base
PostgreSQL standard (`POSTGRES_URI`) hébergeant les tables relationnelles
(`clients`, `product_versions`, `sla_matrix`, `known_issues`).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Optional

import psycopg

from src.backend.core.config import get_settings


@contextmanager
def get_db_connection(database_url: Optional[str] = None) -> Iterator[psycopg.Connection]:
    """Ouvre une connexion PostgreSQL contextualisée avec fermeture automatique.

    Args:
        database_url: DSN PostgreSQL cible. Utilise `get_settings().POSTGRES_URI` si omis.

    Yields:
        Une connexion `psycopg.Connection` prête à exécuter des requêtes SQL.

    Raises:
        psycopg.Error: Si la connexion à PostgreSQL échoue.
    """
    settings = get_settings()
    dsn = database_url or settings.POSTGRES_URI

    # Ouverture de la connexion avec fermeture garantie en sortie de contexte
    with psycopg.connect(dsn) as conn:
        yield conn
