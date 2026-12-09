"""Tests unitaires de la recherche hybride SQL RRF, du cache Redis et du reranking cosinus.

Vérifie :
1. La normalisation des branches de version (`extract_version_branch`).
2. La construction sécurisée de requêtes `OR` pour `websearch_to_tsquery('french', ...)`.
3. Le reranking local par similarité cosinus (`numpy`), le garde-fou norme nulle
   et la suppression des vecteurs bruts après tri.
4. L'étanchéité v2/v3 côté SQL et côté clés de cache Redis, l'absence de vecteurs
   bruts dans Redis et la tolérance aux pannes fail-open.
"""

from collections.abc import Iterator
from contextlib import contextmanager
import json
from typing import Any

import numpy as np
from pgvector import Vector
import pytest

from src.backend.core.config import Settings
from src.backend.rag.embeddings import EmbeddingBatchResult
from src.backend.rag.reranker import (
    RetrievedChunk,
    compute_cosine_similarity,
    rerank_by_cosine_similarity,
)
from src.backend.rag.retriever import (
    HybridRetriever,
    _coerce_embedding_list,
    build_french_websearch_query,
    compute_search_cache_key,
    extract_version_branch,
)


class _FakeEmbeddingsClient:
    """Faux client d'embeddings comptabilisant les appels pour tester le cache recherche."""

    def __init__(self, vector: list[float]) -> None:
        """Initialise le faux client avec un vecteur déterministe.

        Args:
            vector: Vecteur retourné pour toute requête.
        """
        self._vector = vector
        self.calls_count = 0

    def embed_texts(self, texts: list[str]) -> EmbeddingBatchResult:
        """Retourne le vecteur préconfiguré pour chaque texte fourni.

        Args:
            texts: Liste des textes à vectoriser.

        Returns:
            Un `EmbeddingBatchResult` simulé.
        """
        self.calls_count += 1
        return EmbeddingBatchResult(
            embeddings=[list(self._vector) for _ in texts],
            cache_hits=0,
            cache_misses=len(texts),
            batches_count=1,
        )


class _FakeRedisSearchStore:
    """Faux client Redis en mémoire pour tester `rag_search:*` et `rag_corpus_version`."""

    def __init__(self, corpus_version: int = 2) -> None:
        """Initialise le faux Redis avec une version de corpus connue.

        Args:
            corpus_version: Valeur initiale de `rag_corpus_version`.
        """
        self.store: dict[str, str] = {"rag_corpus_version": str(corpus_version)}
        self.ttls: dict[str, int] = {}

    def get(self, key: str) -> str | None:
        """Lit une clé depuis le dictionnaire simulé.

        Args:
            key: Clé Redis cible.

        Returns:
            La valeur associée ou `None`.
        """
        return self.store.get(key)

    def setex(self, key: str, ttl: int, value: str) -> bool:
        """Enregistre une clé avec son TTL simulé.

        Args:
            key: Clé Redis cible.
            ttl: Durée de vie en secondes.
            value: Charge utile JSON.

        Returns:
            `True`.
        """
        self.store[key] = value
        self.ttls[key] = ttl
        return True

    def close(self) -> None:
        """Ferme le faux client Redis (sans effet)."""
        return None


class _BrokenRedisSearchStore:
    """Faux client Redis levant une exception pour valider le comportement fail-open."""

    def get(self, _key: str) -> str | None:
        """Simule une erreur de lecture Redis.

        Raises:
            ConnectionError: Systématiquement pour éprouver le mode fail-open.
        """
        raise ConnectionError("Redis search cache indisponible")

    def setex(self, _key: str, _ttl: int, _value: str) -> bool:
        """Simule une erreur d'écriture Redis.

        Raises:
            ConnectionError: Systématiquement pour éprouver le mode fail-open.
        """
        raise ConnectionError("Redis search cache indisponible")

    def close(self) -> None:
        """Ferme le faux client Redis (sans effet)."""
        return None


class _FakeDbCursor:
    """Faux curseur PostgreSQL enregistrant les requêtes SQL et paramètres exécutés."""

    def __init__(
        self,
        recorded_queries: list[tuple[str, dict[str, Any]]],
        rows_to_return: list[tuple[Any, ...]],
    ) -> None:
        """Initialise le curseur avec les lignes à renvoyer.

        Args:
            recorded_queries: Liste mutable traçant `(sql, params)`.
            rows_to_return: Lignes simulées représentant les résultats SQL RRF.
        """
        self._recorded_queries = recorded_queries
        self._rows_to_return = rows_to_return

    def __enter__(self) -> "_FakeDbCursor":
        """Entre dans le gestionnaire de contexte du curseur."""
        return self

    def __exit__(self, *_args: Any) -> None:
        """Quitte le gestionnaire de contexte du curseur."""
        return None

    def execute(self, sql: str, params: dict[str, Any]) -> None:
        """Enregistre l'instruction SQL et ses paramètres nommés.

        Args:
            sql: Requête SQL exécutée.
            params: Dictionnaire des paramètres liés.
        """
        self._recorded_queries.append((sql, params))

    def fetchall(self) -> list[tuple[Any, ...]]:
        """Retourne les lignes simulées de la recherche RRF."""
        return list(self._rows_to_return)


class _FakeDbConnection:
    """Faux objet connexion PostgreSQL créant des `_FakeDbCursor`."""

    def __init__(
        self,
        recorded_queries: list[tuple[str, dict[str, Any]]],
        rows_to_return: list[tuple[Any, ...]],
    ) -> None:
        """Initialise la fausse connexion.

        Args:
            recorded_queries: Journal des requêtes exécutées.
            rows_to_return: Lignes retournées par `fetchall`.
        """
        self._recorded_queries = recorded_queries
        self._rows_to_return = rows_to_return

    def cursor(self) -> _FakeDbCursor:
        """Retourne un curseur de lecture simulé."""
        return _FakeDbCursor(self._recorded_queries, self._rows_to_return)


# ==============================================================================
# 1. Tests de normalisation de version et de construction FTS
# ==============================================================================


def test_extract_version_branch_normalization() -> None:
    """Vérifie la normalisation stricte des versions produit vers `v2`, `v3` ou `all`.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    assert extract_version_branch("2.4.2") == "v2"
    assert extract_version_branch("2.3.5") == "v2"
    assert extract_version_branch("v2.4.0") == "v2"
    assert extract_version_branch("v2") == "v2"

    assert extract_version_branch("3.1.1") == "v3"
    assert extract_version_branch("3.1.0") == "v3"
    assert extract_version_branch("3.0.0") == "v3"
    assert extract_version_branch("3.2.0-beta") == "v3"
    assert extract_version_branch("v3") == "v3"
    assert extract_version_branch("all") == "all"

    with pytest.raises(ValueError):
        extract_version_branch("")
    with pytest.raises(ValueError):
        extract_version_branch("4.0.0")


def test_build_french_websearch_query_handles_verbose_tickets_safely() -> None:
    """Vérifie la construction `OR` sécurisée sur des tickets techniques verbeux.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    verbose_ticket = (
        'Bonjour, sur "CLI-003" notre service plante avec KI-007, '
        "ImportError: cannot import name 'DataConnector' from 'nexus.core' "
        "et SMTP_TLS=true sur /api/v2/export (-test :5433) !"
    )
    fts_query = build_french_websearch_query(verbose_ticket)

    assert " OR " in fts_query
    assert "KI-007" in fts_query
    assert "DataConnector" in fts_query
    assert "SMTP_TLS" in fts_query
    assert "/api/v2/export" in fts_query
    assert "5433" in fts_query
    # Aucun guillemet ni préfixe '-' de négation websearch ne doit subsister
    assert '"' not in fts_query
    assert " -test" not in fts_query
    assert build_french_websearch_query("   ") == ""


# ==============================================================================
# 2. Tests du Reranker Cosinus (`numpy` + garde-fou norme nulle)
# ==============================================================================


def test_cosine_similarity_and_reranker_reorders_and_strips_embeddings() -> None:
    """Vérifie le tri cosinus exact, le garde-fou norme nulle et le retrait des vecteurs.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    assert compute_cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert compute_cosine_similarity([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]) == 0.0

    query_vec = [1.0, 0.0, 0.0]
    candidates = [
        RetrievedChunk(
            id=1,
            document_id="doc_a",
            source_file="guide_installation_v3.md",
            product_version="v3",
            title="Section A",
            chunk_index=0,
            content="Chunk moins similaire mais classé 1er en RRF",
            rrf_score=0.032,
            vector_score=0.5,
            fts_score=0.4,
            vector_rank=1,
            fts_rank=1,
            embedding=[0.2, 0.9, 0.0],
        ),
        RetrievedChunk(
            id=2,
            document_id="doc_b",
            source_file="faq_erreurs_frequentes.md",
            product_version="all",
            title="Section B",
            chunk_index=1,
            content="Chunk très similaire classé 2e en RRF",
            rrf_score=0.016,
            vector_score=0.98,
            fts_score=0.0,
            vector_rank=2,
            fts_rank=None,
            embedding=[0.99, 0.05, 0.0],
        ),
        RetrievedChunk(
            id=3,
            document_id="doc_c",
            source_file="api_reference.md",
            product_version="v3",
            title="Section C",
            chunk_index=2,
            content="Chunk vecteur nul",
            rrf_score=0.015,
            embedding=[0.0, 0.0, 0.0],
        ),
    ]

    reranked = rerank_by_cosine_similarity(query_vec, candidates, top_k=2)
    assert len(reranked) == 2
    assert reranked[0].id == 2
    assert reranked[1].id == 1
    assert reranked[0].cosine_score > reranked[1].cosine_score
    assert all(chunk.embedding is None for chunk in reranked)

    # Vérifie que le coercing gère nativement un objet pgvector.Vector
    coerced = _coerce_embedding_list(Vector([0.5, -0.25, 0.75]))
    assert coerced is not None
    assert len(coerced) == 3
    assert coerced[0] == pytest.approx(0.5)

    # Vérification du garde-fou norme nulle inclus si top_k=3
    reranked_all = rerank_by_cosine_similarity(query_vec, candidates, top_k=3)
    assert reranked_all[2].id == 3
    assert reranked_all[2].cosine_score == 0.0


# ==============================================================================
# 3. Tests du HybridRetriever (SQL RRF, étanchéité v2/v3, cache Redis sans vecteurs)
# ==============================================================================


def test_hybrid_retriever_version_isolation_and_lightweight_redis_cache() -> None:
    """Vérifie le filtre SQL v2/v3, la trace des scores, le cache hit et l'absence de vecteurs en cache.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    recorded_queries: list[tuple[str, dict[str, Any]]] = []
    fake_rows = [
        (
            10,
            "guide_installation_v2",
            "guide_installation_v2.md",
            "v2",
            "Guide v2 > API v2",
            3,
            "[guide_installation_v2.md | Guide v2 > API v2]\nTimeout 30s /api/v2/export",
            np.array([0.9, 0.1, 0.0], dtype=np.float32),
            0.91,
            0.65,
            1,
            1,
            0.0327868,
        )
    ]

    @contextmanager
    def _fake_db_factory() -> Iterator[_FakeDbConnection]:
        """Retourne une connexion SQL simulée."""
        yield _FakeDbConnection(recorded_queries, fake_rows)

    fake_redis = _FakeRedisSearchStore(corpus_version=2)
    fake_embedder = _FakeEmbeddingsClient([0.95, 0.05, 0.0])
    settings = Settings(rag_top_k=5, rag_candidates_limit=20, rag_rrf_k=60)

    retriever = HybridRetriever(
        settings=settings,
        embeddings_client=fake_embedder,  # type: ignore[arg-type]
        redis_client=fake_redis,
        db_connection_factory=_fake_db_factory,
    )

    query = "Nos exports via /api/v2/export tombent en timeout au bout de 30s"

    # 1er appel v2 : exécute SQL + reranking puis écrit dans Redis sans vecteur brut
    res_1 = retriever.search(query=query, product_version="2.4.2")
    assert res_1.cache_hit is False
    assert res_1.version_branch == "v2"
    assert res_1.corpus_version == 2
    assert res_1.search_method == "hybrid_rrf+cosine_rerank"
    assert res_1.candidates_count == 1
    assert len(res_1.chunks) == 1
    assert res_1.chunks[0].vector_rank == 1
    assert res_1.chunks[0].fts_rank == 1
    assert res_1.chunks[0].rrf_score == pytest.approx(0.0327868)
    assert res_1.chunks[0].cosine_score > 0.99
    assert res_1.chunks[0].embedding is None

    assert len(recorded_queries) == 1
    sql_executed, params_used = recorded_queries[0]
    assert "WHERE product_version IN (%(version_branch)s, 'all')" in sql_executed
    assert params_used["version_branch"] == "v2"
    assert "/api/v2/export" in params_used["fts_query"]

    # Vérifie que Redis stocke le résultat sans les vecteurs bruts de 384 floats
    cache_key_v2 = compute_search_cache_key(query, "v2", top_k=5, corpus_version=2)
    cache_key_v3 = compute_search_cache_key(query, "v3", top_k=5, corpus_version=2)
    assert cache_key_v2 != cache_key_v3
    assert cache_key_v2 in fake_redis.store
    cached_json = json.loads(fake_redis.store[cache_key_v2])
    assert "embedding" not in cached_json["chunks"][0]
    assert cached_json["chunks"][0]["cosine_score"] == pytest.approx(res_1.chunks[0].cosine_score)

    # 2e appel v2 identique : servi directement depuis Redis (aucun nouvel appel DB/embed)
    res_2 = retriever.search(query=query, product_version="2.4.2")
    assert res_2.cache_hit is True
    assert len(recorded_queries) == 1
    assert fake_embedder.calls_count == 1
    assert res_2.chunks[0].source_file == "guide_installation_v2.md"

    # Un appel sur la même requête en v3 n'utilise pas le cache v2 et filtre SQL sur 'v3'
    res_v3 = retriever.search(query=query, product_version="3.1.0")
    assert res_v3.cache_hit is False
    assert res_v3.version_branch == "v3"
    assert len(recorded_queries) == 2
    assert recorded_queries[1][1]["version_branch"] == "v3"


def test_hybrid_retriever_fail_open_when_redis_unavailable() -> None:
    """Vérifie que `HybridRetriever` fonctionne en mode dégradé si Redis est en panne.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    recorded_queries: list[tuple[str, dict[str, Any]]] = []
    fake_rows = [
        (
            1,
            "guide_installation_v3",
            "guide_installation_v3.md",
            "v3",
            "Guide v3",
            0,
            "[guide_installation_v3.md | Guide v3]\nSMTP_TLS=true",
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            0.95,
            0.5,
            1,
            1,
            0.0327,
        )
    ]

    @contextmanager
    def _fake_db_factory() -> Iterator[_FakeDbConnection]:
        """Retourne une connexion SQL simulée."""
        yield _FakeDbConnection(recorded_queries, fake_rows)

    retriever = HybridRetriever(
        settings=Settings(),
        embeddings_client=_FakeEmbeddingsClient([1.0, 0.0, 0.0]),  # type: ignore[arg-type]
        redis_client=_BrokenRedisSearchStore(),
        db_connection_factory=_fake_db_factory,
    )

    result = retriever.search(query="Configuration SMTP_TLS", product_version="3.1.0")
    assert result.cache_hit is False
    assert len(result.chunks) == 1
    assert result.chunks[0].source_file == "guide_installation_v3.md"
