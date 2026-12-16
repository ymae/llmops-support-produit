"""Tests unitaires de la recherche filtrée Meilisearch et du reranking cosinus.

Vérifie de manière 100 % déterministe et hors-ligne :
1. `extract_version_branch` et `build_meili_version_filter` (`v2`, `v3`, `all`,
   `exclude_sources=["known_issues.csv"]`).
2. `compute_cosine_similarity` (vecteurs identiques, orthogonaux, norme nulle,
   dimensions incompatibles ou tableaux vides).
3. `rerank_hits` (tri cosinus décroissant, plafond `max_per_document=2`, repli
   sur `_rankingScore` sans vecteurs, aucun vecteur brut conservé).
4. `search_chunks` et `search_and_rerank_chunks` (mode hybride avec `filter` +
   `retrieveVectors` + `showRankingScore`, et repli textuel préservant le filtre).
"""

from typing import Any
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
import pytest

from src.backend.core.config import Settings
from src.backend.core.rerank_service import (
    RetrievedChunk,
    compute_cosine_similarity,
    extract_hit_vector,
    rerank_hits,
)
from src.backend.core.search_service import (
    RetrievalResult,
    build_meili_version_filter,
    extract_version_branch,
    search_and_rerank_chunks,
    search_chunks,
)


class _FakeMeiliIndex:
    """Faux index Meilisearch enregistrant les requêtes et paramètres reçus."""

    def __init__(self, hits: list[dict[str, Any]]) -> None:
        """Initialise le faux index avec une liste prédéfinie de hits.

        Args:
            hits: Documents bruts retournés lors des appels `search`.
        """
        self._hits = hits
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def search(self, query: str, params: dict[str, Any]) -> dict[str, Any]:
        """Enregistre la requête et les paramètres puis retourne les hits simulés.

        Args:
            query: Texte de recherche envoyé à Meilisearch.
            params: Options de recherche (`filter`, `hybrid`, `retrieveVectors`, etc.).

        Returns:
            Dictionnaire compatible avec la réponse du client Meilisearch.
        """
        self.calls.append((query, dict(params)))
        return {
            "hits": list(self._hits),
            "estimatedTotalHits": len(self._hits),
        }


# ==============================================================================
# 1. Tests de normalisation de version et de construction des filtres Meilisearch
# ==============================================================================


def test_extract_version_branch_and_build_meili_version_filter() -> None:
    """Vérifie `extract_version_branch` et `build_meili_version_filter` sur `v2`, `v3` et `all`.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    assert extract_version_branch("2.4.2") == "v2"
    assert extract_version_branch("2.3.5") == "v2"
    assert extract_version_branch("v2.4.0") == "v2"
    assert extract_version_branch("v2") == "v2"

    assert extract_version_branch("3.1.0") == "v3"
    assert extract_version_branch("3.1.1") == "v3"
    assert extract_version_branch("3.2.0-beta") == "v3"
    assert extract_version_branch("v3") == "v3"
    assert extract_version_branch("all") == "all"

    with pytest.raises(ValueError):
        extract_version_branch("")
    with pytest.raises(ValueError):
        extract_version_branch("   ")
    with pytest.raises(ValueError):
        extract_version_branch("4.0.0")

    # Vérifie les filtres générés pour v2, v3, all et exclude_sources
    assert build_meili_version_filter("2.4.2") == 'metadata.version IN ["2.4.2", "v2", "all"]'
    assert build_meili_version_filter("3.1.0") == 'metadata.version IN ["3.1.0", "v3", "all"]'
    assert build_meili_version_filter("all") == 'metadata.version IN ["all"]'
    assert build_meili_version_filter("v2") == 'metadata.version IN ["v2", "all"]'
    assert build_meili_version_filter(None) is None

    filter_v2_excl = build_meili_version_filter(
        product_version="2.4.2",
        exclude_sources=["known_issues.csv"],
    )
    assert filter_v2_excl == (
        'metadata.version IN ["2.4.2", "v2", "all"] AND source != "known_issues.csv"'
    )

    filter_only_excl = build_meili_version_filter(
        product_version=None,
        exclude_sources=["known_issues.csv"],
    )
    assert filter_only_excl == 'source != "known_issues.csv"'


# ==============================================================================
# 2. Tests de `compute_cosine_similarity` et `extract_hit_vector`
# ==============================================================================


def test_compute_cosine_similarity_cases_and_validation() -> None:
    """Vérifie les cas nominaux, norme nulle et erreurs de dimension de `compute_cosine_similarity`.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    # Vecteurs identiques et opposés
    assert compute_cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert compute_cosine_similarity([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]) == pytest.approx(-1.0)

    # Vecteurs orthogonaux
    assert compute_cosine_similarity([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) == pytest.approx(0.0)

    # Garde-fou norme nulle (évite division par zéro / NaN)
    assert compute_cosine_similarity([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]) == 0.0
    assert compute_cosine_similarity([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]) == 0.0

    # Dimensions invalides ou vecteurs vides -> ValueError
    with pytest.raises(ValueError):
        compute_cosine_similarity([], [1.0, 0.0])
    with pytest.raises(ValueError):
        compute_cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


def test_extract_hit_vector_formats() -> None:
    """Vérifie l'extraction du vecteur `_vectors.default` aux formats liste et Meilisearch.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    assert extract_hit_vector({"_vectors": {"default": [0.5, 0.5, 0.0]}}) == [0.5, 0.5, 0.0]
    assert extract_hit_vector(
        {"_vectors": {"default": {"embeddings": [[0.2, 0.8, 0.0]]}}}
    ) == [0.2, 0.8, 0.0]
    assert extract_hit_vector({"id": "c-1"}) is None
    assert extract_hit_vector({"_vectors": {"default": []}}) is None


# ==============================================================================
# 3. Tests de `rerank_hits` (tri cosinus, max_per_document, repli, sans vecteurs)
# ==============================================================================


def test_rerank_hits_sorts_by_cosine_enforces_max_per_document_and_strips_vectors() -> None:
    """Vérifie le tri cosinus décroissant, le plafond par document et l'absence de vecteur brut.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    query_vector = [1.0, 0.0, 0.0]
    hits = [
        {
            "id": "doc_a-chunk-0",
            "document_id": "doc_a",
            "source": "guide_installation_v3.md",
            "title": "Guide v3 > Intro",
            "chunk_index": 0,
            "content": "Chunk A0 moyennement proche",
            "metadata": {"version": "v3", "source": "guide_installation_v3.md"},
            "_rankingScore": 0.90,
            "_vectors": {"default": [0.6, 0.8, 0.0]},
        },
        {
            "id": "doc_b-chunk-0",
            "document_id": "doc_b",
            "source": "faq_erreurs_frequentes.md",
            "title": "FAQ > Chunk 0",
            "chunk_index": 0,
            "content": "Chunk B0 très proche",
            "metadata": {"version": "all", "source": "faq_erreurs_frequentes.md"},
            "_rankingScore": 0.50,
            "_vectors": {"default": [0.99, 0.1, 0.0]},
        },
        {
            "id": "doc_b-chunk-1",
            "document_id": "doc_b",
            "source": "faq_erreurs_frequentes.md",
            "title": "FAQ > Chunk 1",
            "chunk_index": 1,
            "content": "Chunk B1 proche",
            "metadata": {"version": "all", "source": "faq_erreurs_frequentes.md"},
            "_rankingScore": 0.45,
            "_vectors": {"default": [0.95, 0.2, 0.0]},
        },
        {
            "id": "doc_b-chunk-2",
            "document_id": "doc_b",
            "source": "faq_erreurs_frequentes.md",
            "title": "FAQ > Chunk 2",
            "chunk_index": 2,
            "content": "Chunk B2 doit être plafonné par max_per_document=2",
            "metadata": {"version": "all", "source": "faq_erreurs_frequentes.md"},
            "_rankingScore": 0.40,
            "_vectors": {"default": [0.92, 0.3, 0.0]},
        },
    ]

    reranked = rerank_hits(
        query_vector=query_vector,
        hits=hits,
        top_k=5,
        max_per_document=2,
    )

    assert len(reranked) == 3
    # doc_b-chunk-2 est exclu car doc_b a déjà 2 chunks sélectionnés
    assert [chunk.id for chunk in reranked] == [
        "doc_b-chunk-0",
        "doc_b-chunk-1",
        "doc_a-chunk-0",
    ]
    assert reranked[0].cosine_score > reranked[1].cosine_score > reranked[2].cosine_score
    # Aucun vecteur brut ne doit être conservé sur RetrievedChunk
    for chunk in reranked:
        assert isinstance(chunk, RetrievedChunk)
        assert not hasattr(chunk, "embedding")
        assert not hasattr(chunk, "_vectors")


def test_rerank_hits_fallback_to_ranking_score_without_vectors_and_edge_cases() -> None:
    """Vérifie le repli `_rankingScore` sans vecteurs et la validation des bornes.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    hits = [
        {
            "id": "c-low",
            "document_id": "doc_1",
            "source": "api_reference.md",
            "title": "API",
            "chunk_index": 0,
            "content": "Moins pertinent",
            "metadata": {"version": "v3"},
            "_rankingScore": 0.41,
        },
        {
            "id": "c-high",
            "document_id": "doc_2",
            "source": "release_notes_v3.md",
            "title": "Release Notes",
            "chunk_index": 0,
            "content": "Plus pertinent",
            "metadata": {"version": "v3"},
            "_rankingScore": 0.87,
        },
    ]

    # Sans query_vector -> repli strict sur _rankingScore
    fallback_chunks = rerank_hits(query_vector=None, hits=hits, top_k=5, max_per_document=2)
    assert [chunk.id for chunk in fallback_chunks] == ["c-high", "c-low"]
    assert fallback_chunks[0].cosine_score == pytest.approx(0.87)
    assert fallback_chunks[1].cosine_score == pytest.approx(0.41)

    assert rerank_hits(query_vector=[1.0, 0.0], hits=[], top_k=5) == []
    assert rerank_hits(query_vector=[1.0, 0.0], hits=hits, top_k=0) == []

    with pytest.raises(ValueError):
        rerank_hits(query_vector=None, hits=hits, top_k=-1)
    with pytest.raises(ValueError):
        rerank_hits(query_vector=None, hits=hits, max_per_document=0)


# ==============================================================================
# 4. Tests de `search_chunks` et `search_and_rerank_chunks` (hybride & fallback)
# ==============================================================================


@pytest.mark.asyncio
async def test_search_chunks_and_rerank_hybrid_mode_with_filter_and_vectors() -> None:
    """Vérifie le mode hybride (`filter`, `retrieveVectors`, `hybrid`) et le reranking final.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    fake_hits = [
        {
            "id": "guide_installation_v2-chunk-0",
            "document_id": "guide_installation_v2",
            "source": "guide_installation_v2.md",
            "title": "Guide v2 > Export",
            "chunk_index": 0,
            "content": "Utiliser /api/v2/export/async pour les gros exports.",
            "metadata": {"version": "v2", "source": "guide_installation_v2.md"},
            "_rankingScore": 0.72,
            "_vectors": {"default": [0.98, 0.1, 0.0]},
        },
        {
            "id": "faq_erreurs_frequentes-chunk-1",
            "document_id": "faq_erreurs_frequentes",
            "source": "faq_erreurs_frequentes.md",
            "title": "FAQ > Timeout",
            "chunk_index": 1,
            "content": "Délai par défaut 30s.",
            "metadata": {"version": "all", "source": "faq_erreurs_frequentes.md"},
            "_rankingScore": 0.91,
            "_vectors": {"default": [0.4, 0.9, 0.0]},
        },
    ]
    fake_index = _FakeMeiliIndex(fake_hits)
    settings = Settings(
        CHUNKS_INDEX="chunks",
        rag_top_k=5,
        rag_candidates_limit=12,
        rag_max_chunks_per_doc=2,
        rag_semantic_ratio=0.8,
    )

    with (
        patch("src.backend.core.search_service.meili_client.get_index", return_value=fake_index),
        patch(
            "src.backend.core.search_service.generate_embeddings",
            new=AsyncMock(return_value=[[1.0, 0.0, 0.0]]),
        ) as mock_embed,
    ):
        # Appel direct à search_chunks
        raw_res = await search_chunks(
            query="Timeout sur /api/v2/export",
            k=12,
            use_embeddings=True,
            product_version="2.4.2",
            exclude_sources=["known_issues.csv"],
            retrieve_vectors=True,
            show_ranking_score=True,
        )
        assert raw_res["search_method"] == "hybrid"
        assert mock_embed.await_count == 1

        # Appel orchestré search_and_rerank_chunks avec query_vector précalculé (0 appel TEI supplémentaire)
        reranked_res = await search_and_rerank_chunks(
            query="Timeout sur /api/v2/export",
            product_version="2.4.2",
            exclude_sources=["known_issues.csv"],
            query_vector=[1.0, 0.0, 0.0],
            settings=settings,
        )

    assert isinstance(reranked_res, RetrievalResult)
    assert reranked_res.search_method == "hybrid+cosine_rerank"
    assert reranked_res.version_branch == "v2"
    assert reranked_res.candidates_count == 2
    assert [c.id for c in reranked_res.chunks] == [
        "guide_installation_v2-chunk-0",
        "faq_erreurs_frequentes-chunk-1",
    ]
    assert reranked_res.max_cosine_score == pytest.approx(reranked_res.chunks[0].cosine_score)
    assert RetrievalResult(chunks=[]).max_cosine_score == 0.0

    # Vérification stricte des paramètres Meilisearch transmis
    assert len(fake_index.calls) == 2
    _, meili_params = fake_index.calls[1]
    assert meili_params["filter"] == 'metadata.version IN ["2.4.2", "v2", "all"] AND source != "known_issues.csv"'
    assert meili_params["retrieveVectors"] is True
    assert meili_params["showRankingScore"] is True
    assert meili_params["limit"] == 12
    assert meili_params["hybrid"] == {"semanticRatio": 0.8, "embedder": "default"}


@pytest.mark.asyncio
async def test_search_and_rerank_text_fallback_preserves_version_filter() -> None:
    """Vérifie le repli textuel lorsque TEI échoue tout en préservant le filtre version.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    fake_hits = [
        {
            "id": "guide_installation_v3-chunk-0",
            "document_id": "guide_installation_v3",
            "source": "guide_installation_v3.md",
            "title": "Guide v3 > SMTP",
            "chunk_index": 0,
            "content": "Configurer SMTP_TLS=true dans .env.",
            "metadata": {"version": "v3", "source": "guide_installation_v3.md"},
            "_rankingScore": 0.78,
        }
    ]
    fake_index = _FakeMeiliIndex(fake_hits)
    settings = Settings(rag_top_k=3, rag_candidates_limit=10, rag_max_chunks_per_doc=2)

    with (
        patch("src.backend.core.search_service.meili_client.get_index", return_value=fake_index),
        patch(
            "src.backend.core.search_service.generate_embeddings",
            new=AsyncMock(side_effect=RuntimeError("TEI indisponible")),
        ),
    ):
        result = await search_and_rerank_chunks(
            query="Configuration SMTP_TLS",
            product_version="3.1.0",
            exclude_sources=["known_issues.csv"],
            settings=settings,
        )

    assert result.search_method == "text+cosine_rerank"
    assert result.version_branch == "v3"
    assert len(result.chunks) == 1
    assert result.chunks[0].cosine_score == pytest.approx(0.78)

    # Le filtre de version et exclude_sources doivent être conservés en fallback textuel
    assert len(fake_index.calls) == 1
    _, text_params = fake_index.calls[0]
    assert "hybrid" not in text_params
    assert text_params["showRankingScore"] is True
    assert text_params["filter"] == (
        'metadata.version IN ["3.1.0", "v3", "all"] AND source != "known_issues.csv"'
    )

    with pytest.raises(HTTPException) as exc_info:
        await search_chunks(query="   ", k=5)
    assert exc_info.value.status_code == 422

    with pytest.raises(ValueError):
        await search_and_rerank_chunks(query="   ", product_version="3.1.0", settings=settings)
