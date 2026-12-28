"""Package de persistance PostgreSQL pour les métadonnées métier (Nexus Platform V2)."""

from src.backend.db.connection import get_db_connection
from src.backend.db.repository import (
    ClientProfile,
    DeterministicLookupBundle,
    KnownIssueRecord,
    ProductVersionInfo,
    SlaTarget,
    SupportRepository,
    build_french_websearch_query,
)
from src.backend.db.schema import SCHEMA_DDL_STATEMENTS, ensure_database_schema

__all__ = [
    "ClientProfile",
    "DeterministicLookupBundle",
    "KnownIssueRecord",
    "ProductVersionInfo",
    "SCHEMA_DDL_STATEMENTS",
    "SlaTarget",
    "SupportRepository",
    "build_french_websearch_query",
    "ensure_database_schema",
    "get_db_connection",
]
