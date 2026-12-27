"""Tests unitaires et fonctionnels du pipeline d'ingestion RAGOps V2.

Vérifie de manière 100 % déterministe et hors-ligne :
1. Le chargement des 4 CSV métier (`clients.csv`, `product_versions.csv`,
   `sla_matrix.csv`, `known_issues.csv`), des 5 guides Markdown et de `tickets.csv`.
2. L'anonymisation stricte (`client_id` exclu) et la jointure `resolution_id` ->
   `workaround` / `fixed_in_version` sur `tickets.csv`.
3. L'idempotence du schéma DDL (`ensure_database_schema`) et des 4 upserts SQL
   sur connexion PostgreSQL mockée (sans dépendance `pgvector`).
4. L'exécution bout-en-bout mockée de `run_full_ingestion` et la sécurité / contrat
   de la route `POST /api/v1/ingest` (401/403, 200 Bearer & JWT, 404, 502).
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.backend.core.chunking import chunk_markdown
from src.backend.core.config import Settings
from src.backend.core.ingestion import (
    build_known_issue_embedding_text,
    load_csv_documents,
    load_csv_rows,
    load_md_documents,
    parse_affected_versions,
    parse_bool_flag,
    run_full_ingestion,
    upsert_clients,
    upsert_known_issues,
    upsert_product_versions,
    upsert_sla_matrix,
)
from src.backend.core.schemas import IngestResponse
from src.backend.db.schema import ensure_database_schema


class _FakeSqlCursor:
    """Faux curseur PostgreSQL enregistrant les instructions `executemany`."""

    def __init__(
        self,
        recorded_batches: list[tuple[str, list[tuple[Any, ...]]]],
    ) -> None:
        """Initialise le curseur simulé avec un journal des lots SQL.

        Args:
            recorded_batches: Liste mutable collectant `(sql, params)`.
        """
        self._recorded_batches = recorded_batches

    def __enter__(self) -> "_FakeSqlCursor":
        """Entre dans le gestionnaire de contexte du curseur simulé.

        Returns:
            L'instance `_FakeSqlCursor` courante.
        """
        return self

    def __exit__(self, *_args: Any) -> None:
        """Quitte le gestionnaire de contexte du curseur simulé.

        Args:
            *_args: Informations d'exception éventuelles ignorées.

        Returns:
            None.
        """
        return None

    def executemany(self, sql: str, params: list[tuple[Any, ...]]) -> None:
        """Enregistre la requête SQL paramétrée et ses tuples d'entrée.

        Args:
            sql: Requête SQL d'upsert exécutée.
            params: Liste de tuples transmise par l'upsert.

        Returns:
            None.
        """
        self._recorded_batches.append((sql, list(params)))


class _FakeSqlConnection:
    """Fausse connexion PostgreSQL traçant DDL, lots `executemany` et `commit`."""

    def __init__(self) -> None:
        """Initialise les journaux d'exécution DDL, SQL et commits."""
        self.ddl_statements: list[str] = []
        self.batches: list[tuple[str, list[tuple[Any, ...]]]] = []
        self.commit_count: int = 0

    def execute(self, sql: str) -> None:
        """Enregistre une instruction DDL exécutée directement sur la connexion.

        Args:
            sql: Instruction DDL SQL.

        Returns:
            None.
        """
        self.ddl_statements.append(sql)

    def cursor(self) -> _FakeSqlCursor:
        """Retourne un faux curseur lié au journal des lots SQL.

        Returns:
            Une instance `_FakeSqlCursor`.
        """
        return _FakeSqlCursor(self.batches)

    def commit(self) -> None:
        """Incrémente le compteur de validations transactionnelles.

        Returns:
            None.
        """
        self.commit_count += 1


# ==============================================================================
# 1. Chargement des 4 CSV métier, des 5 guides .md et anonymisation tickets.csv
# ==============================================================================


def test_load_four_business_csvs_and_helpers() -> None:
    """Vérifie le chargement et les transformations des 4 CSV métier réels.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    tabular_dir = Path("donnees/donnees_tabulaire")
    clients = load_csv_rows(tabular_dir / "clients.csv")
    versions = load_csv_rows(tabular_dir / "product_versions.csv")
    sla = load_csv_rows(tabular_dir / "sla_matrix.csv")
    known_issues = load_csv_rows(tabular_dir / "known_issues.csv")

    assert len(clients) == 15
    assert len(versions) == 8
    assert len(sla) == 15
    assert len(known_issues) == 13

    assert parse_bool_flag("true") is True
    assert parse_bool_flag("TRUE") is True
    assert parse_bool_flag("false") is False

    ki_007 = next(row for row in known_issues if row["issue_id"] == "KI-007")
    assert parse_affected_versions(ki_007["affected_versions"]) == ["3.0.0", "3.1.0"]

    embed_text = build_known_issue_embedding_text(ki_007)
    assert "KI-007" in embed_text
    assert ki_007["component"] in embed_text
    assert ki_007["title"] in embed_text
    assert ki_007["symptoms"] in embed_text

    with pytest.raises(FileNotFoundError):
        load_csv_rows(tabular_dir / "fichier_inexistant.csv")


def test_load_five_markdown_guides_versions_and_chunking() -> None:
    """Vérifie le chargement des 5 guides Markdown, leurs versions et leur chunking.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    docs = load_md_documents(Path("donnees/sources_documentaires"))
    assert len(docs) == 5

    versions_by_source = {doc.metadata["source"]: doc.metadata["version"] for doc in docs}
    assert versions_by_source == {
        "api_reference.md": "v3",
        "faq_erreurs_frequentes.md": "all",
        "guide_installation_v2.md": "v2",
        "guide_installation_v3.md": "v3",
        "release_notes_v3.md": "v3",
    }

    # Vérifie que les blocs de code bash contenant '# ...' ne deviennent pas des titres
    faq_doc = next(doc for doc in docs if doc.metadata["source"] == "faq_erreurs_frequentes.md")
    faq_chunks = chunk_markdown(faq_doc.text)
    assert len(faq_chunks) > 0
    assert all("Linux" not in chunk["title"] for chunk in faq_chunks)
    assert any("ntpdate" in chunk["content"] for chunk in faq_chunks)


def test_load_csv_documents_anonymizes_client_id_and_enriches_resolutions() -> None:
    """Vérifie l'exclusion de `client_id` et la jointure `resolution_id` sur `tickets.csv`.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    tabular_dir = Path("donnees/donnees_tabulaire")
    docs = load_csv_documents(tabular_dir)

    ki_docs = [doc for doc in docs if doc.metadata["source"] == "known_issues.csv"]
    ticket_docs = [doc for doc in docs if doc.metadata["source"] == "tickets.csv"]

    assert len(ki_docs) == 13
    assert len(ticket_docs) == 20

    # Vérification stricte de l'anonymisation : aucun identifiant client ne doit fuiter
    for ticket_doc in ticket_docs:
        assert "client_id" not in ticket_doc.text
        assert "client_id" not in ticket_doc.metadata
        assert "CLI-" not in ticket_doc.text

    # TK-001 (résolu via KI-007) doit recevoir workaround et fixed_in_version
    tk_001 = next(doc for doc in ticket_docs if doc.id == "TK-001")
    assert "workaround :" in tk_001.text
    assert "from nexus.connectors import DataConnector" in tk_001.text
    assert "fixed_in_version : 3.1.1" in tk_001.text
    assert tk_001.metadata["version"] == ["3.1.0"]

    # TK-004 (resolution_id=null) ne doit pas être enrichi à tort
    tk_004 = next(doc for doc in ticket_docs if doc.id == "TK-004")
    assert "workaround :" not in tk_004.text
    assert "fixed_in_version :" not in tk_004.text


# ==============================================================================
# 2. Idempotence DDL (`ensure_database_schema`) et des 4 upserts SQL mockés
# ==============================================================================


def test_ensure_database_schema_creates_tables_and_gin_without_pgvector() -> None:
    """Vérifie la création idempotente du schéma SQL standard sans extension `pgvector`.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    fake_conn = _FakeSqlConnection()
    ensure_database_schema(fake_conn)  # type: ignore[arg-type]

    joined_ddl = "\n".join(fake_conn.ddl_statements)
    assert fake_conn.commit_count == 1
    assert "CREATE TABLE IF NOT EXISTS clients" in joined_ddl
    assert "CREATE TABLE IF NOT EXISTS product_versions" in joined_ddl
    assert "CREATE TABLE IF NOT EXISTS sla_matrix" in joined_ddl
    assert "CREATE TABLE IF NOT EXISTS known_issues" in joined_ddl
    assert "embedding DOUBLE PRECISION[] NOT NULL" in joined_ddl
    assert "fts_content tsvector GENERATED ALWAYS AS" in joined_ddl
    assert "idx_known_issues_affected_versions_gin" in joined_ddl
    assert "idx_known_issues_fts_gin" in joined_ddl
    # Conformité stricte : aucune dépendance ni extension pgvector
    assert "vector" not in joined_ddl.lower().replace("tsvector", "")


def test_sql_upserts_are_idempotent_and_validate_embedding_alignment() -> None:
    """Vérifie les 4 upserts SQL `ON CONFLICT`, leur idempotence et les types passés.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    tabular_dir = Path("donnees/donnees_tabulaire")
    clients_rows = load_csv_rows(tabular_dir / "clients.csv")
    versions_rows = load_csv_rows(tabular_dir / "product_versions.csv")
    sla_rows = load_csv_rows(tabular_dir / "sla_matrix.csv")
    ki_rows = load_csv_rows(tabular_dir / "known_issues.csv")
    ki_embeddings = [[0.1, 0.2, 0.3] for _ in ki_rows]

    fake_conn = _FakeSqlConnection()

    # Double exécution pour valider l'idempotence des 4 upserts
    for _ in range(2):
        assert upsert_clients(fake_conn, clients_rows) == 15  # type: ignore[arg-type]
        assert upsert_product_versions(fake_conn, versions_rows) == 8  # type: ignore[arg-type]
        assert upsert_sla_matrix(fake_conn, sla_rows) == 15  # type: ignore[arg-type]
        assert upsert_known_issues(fake_conn, ki_rows, ki_embeddings) == 13  # type: ignore[arg-type]

    assert len(fake_conn.batches) == 8
    for sql_stmt, _ in fake_conn.batches:
        assert "ON CONFLICT" in sql_stmt
        assert "DO UPDATE SET" in sql_stmt

    # Vérifie que les vecteurs known_issues sont passés en list[float] natifs
    _, ki_params = fake_conn.batches[3]
    assert isinstance(ki_params[0][1], list)
    assert isinstance(ki_params[0][8], list)
    assert all(isinstance(coord, float) for coord in ki_params[0][8])

    # Désalignement lignes / vecteurs -> ValueError explicite
    with pytest.raises(ValueError, match="Désalignement"):
        upsert_known_issues(fake_conn, ki_rows, [[0.1, 0.2, 0.3]])  # type: ignore[arg-type]


# ==============================================================================
# 3. Pipeline complet `run_full_ingestion` & Route `POST /api/v1/ingest`
# ==============================================================================


@pytest.mark.asyncio
async def test_run_full_ingestion_end_to_end_mocked(
    read_json_logs: Callable[[], list[dict[str, Any]]],
    tmp_path: Path,
) -> None:
    """Vérifie `run_full_ingestion` avec PostgreSQL, TEI, Meilisearch et Redis mockés.

    Args:
        read_json_logs: Fixture lisant le fichier JSONL isolé.
        tmp_path: Répertoire temporaire pour tester le cas répertoire manquant.

    Returns:
        None.
    """
    fake_conn = _FakeSqlConnection()

    @contextmanager
    def _fake_db_factory() -> Iterator[_FakeSqlConnection]:
        """Fournit la fausse connexion SQL transactionnelle."""
        yield fake_conn

    embedder_calls: list[tuple[int, str]] = []

    async def _fake_embedder(texts: list[str], input_type: str = "passage") -> list[list[float]]:
        """Simule la vectorisation TEI avec suivi du `input_type`."""
        embedder_calls.append((len(texts), input_type))
        return [[0.25, 0.5, 0.75] for _ in texts]

    meili_docs_received: list[int] = []

    async def _fake_meili_ingest(documents: list[Any]) -> dict[str, Any]:
        """Simule l'indexation dans Meilisearch sans tâche asynchrone réseau."""
        meili_docs_received.append(len(documents))
        return {
            "indexed": len(documents),
            "chunks_created": 44,
            "embeddings_generated": 44,
            "document_task": None,
            "chunk_task": None,
        }

    settings = Settings(data_dir="donnees", rag_enabled=True)
    with patch("src.backend.core.ingestion.bump_corpus_version", return_value=3):
        result = await run_full_ingestion(
            settings=settings,
            db_connection_factory=_fake_db_factory,
            embedder=_fake_embedder,
            meili_ingest_fn=_fake_meili_ingest,
        )

    assert isinstance(result, IngestResponse)
    assert result.status == "ok"
    assert result.csv_counts == {
        "clients": 15,
        "product_versions": 8,
        "sla_matrix": 15,
        "known_issues": 13,
    }
    assert result.markdown_documents_count == 5
    # 5 guides .md + 13 known_issues.csv + 20 tickets.csv = 38 documents
    assert result.meilisearch_documents_indexed == 38
    assert meili_docs_received == [38]
    assert result.chunks_created == 44
    assert result.embeddings_total == 57
    assert result.corpus_version == 3
    assert result.duration_ms >= 0.0

    # Vérifie le commit transactionnel PostgreSQL et input_type="passage"
    assert fake_conn.commit_count == 2
    assert embedder_calls == [(13, "passage")]

    logs = read_json_logs()
    assert any(entry["event"] == "rag_ingest_completed" for entry in logs)

    # Répertoire absent -> FileNotFoundError
    missing_settings = Settings(data_dir=str(tmp_path / "absent"))
    with pytest.raises(FileNotFoundError):
        await run_full_ingestion(
            settings=missing_settings,
            db_connection_factory=_fake_db_factory,
            embedder=_fake_embedder,
            meili_ingest_fn=_fake_meili_ingest,
        )


@pytest.mark.asyncio
async def test_ingest_endpoint_security_bearer_jwt_and_error_handling(
    async_client: httpx.AsyncClient,
    valid_auth_headers: dict[str, str],
    valid_jwt_headers: dict[str, str],
    read_json_logs: Callable[[], list[dict[str, Any]]],
) -> None:
    """Vérifie la protection Bearer/JWT (401/403), le succès 200 et les erreurs 404/502 sur `POST /api/v1/ingest`.

    Args:
        async_client: Client HTTP asynchrone branché sur FastAPI.
        valid_auth_headers: En-tête Bearer statique valide.
        valid_jwt_headers: En-tête JWT HS256 opérateur valide.
        read_json_logs: Utilitaire de lecture du log JSONL isolé.

    Returns:
        None.
    """
    # 1. Absence de jeton -> HTTP 401
    unauth_res = await async_client.post("/api/v1/ingest")
    assert unauth_res.status_code == 401

    # 2. Jeton invalide -> HTTP 403
    bad_res = await async_client.post(
        "/api/v1/ingest",
        headers={"Authorization": "Bearer jeton-invalide"},
    )
    assert bad_res.status_code == 403

    mocked_summary = IngestResponse(
        status="ok",
        csv_counts={
            "clients": 15,
            "product_versions": 8,
            "sla_matrix": 15,
            "known_issues": 13,
        },
        markdown_documents_count=5,
        meilisearch_documents_indexed=38,
        chunks_created=44,
        embeddings_total=57,
        embedding_cache_hits=0,
        embedding_cache_misses=57,
        corpus_version=2,
        duration_ms=98.5,
    )

    # 3. Succès HTTP 200 avec Bearer statique
    with patch(
        "src.backend.api.main.run_full_ingestion",
        new=AsyncMock(return_value=mocked_summary),
    ) as mock_ingest:
        bearer_res = await async_client.post("/api/v1/ingest", headers=valid_auth_headers)
    assert bearer_res.status_code == 200
    mock_ingest.assert_awaited_once()
    parsed_bearer = IngestResponse.model_validate(bearer_res.json())
    assert parsed_bearer.meilisearch_documents_indexed == 38

    # 4. Succès HTTP 200 avec jeton JWT HS256 signé
    with patch(
        "src.backend.api.main.run_full_ingestion",
        new=AsyncMock(return_value=mocked_summary),
    ) as mock_jwt_ingest:
        jwt_res = await async_client.post("/api/v1/ingest", headers=valid_jwt_headers)
    assert jwt_res.status_code == 200
    mock_jwt_ingest.assert_awaited_once()
    parsed_jwt = IngestResponse.model_validate(jwt_res.json())
    assert parsed_jwt.csv_counts["known_issues"] == 13

    # 5. Fichier source manquant -> HTTP 404
    with patch(
        "src.backend.api.main.run_full_ingestion",
        new=AsyncMock(side_effect=FileNotFoundError("Fichier CSV manquant")),
    ):
        not_found_res = await async_client.post("/api/v1/ingest", headers=valid_jwt_headers)
    assert not_found_res.status_code == 404

    # 6. Erreur infrastructurelle -> HTTP 502
    with patch(
        "src.backend.api.main.run_full_ingestion",
        new=AsyncMock(side_effect=RuntimeError("Meilisearch indisponible")),
    ):
        bad_gw_res = await async_client.post("/api/v1/ingest", headers=valid_jwt_headers)
    assert bad_gw_res.status_code == 502

    logs = read_json_logs()
    events = [entry["event"] for entry in logs]
    assert "auth_missing_token" in events
    assert "auth_invalid_token" in events
    assert events.count("rag_ingest_error") == 2
