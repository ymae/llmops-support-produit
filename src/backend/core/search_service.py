"""Service de recherche hybride Meilisearch, filtrage strict de version et reranking cosinus.

Ce module expose :
- `RetrievalResult` : résultat structuré d'une recherche et de son reranking.
- `extract_version_branch` : normalisation d'une version produit en branche (`v2`, `v3`, `all`).
- `build_meili_version_filter` : construction du filtre Meilisearch sur `metadata.version` et `source`.
- `search_documents` : recherche textuelle dans l'index des documents complets.
- `search_chunks` : recherche hybride ou textuelle dans l'index des fragments.
- `search_and_rerank_chunks` : orchestration asynchrone recherche Meilisearch + reranking cosinus.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Dict, Optional

from fastapi import HTTPException

from src.backend.core.clients import meili_client
from src.backend.core.config import Settings, get_settings
from src.backend.core.embeddings import generate_embeddings
from src.backend.core.rerank_service import RetrievedChunk, rerank_hits
from src.backend.observability.logger import log_structured_event


@dataclass(frozen=True)
class RetrievalResult:
    """Résultat complet d'une recherche Meilisearch suivie d'un reranking cosinus.

    Attributes:
        chunks: Liste finale ordonnée des fragments `RetrievedChunk` rerankés.
        search_method: Stratégie de recherche exécutée (`hybrid+cosine_rerank`, `text+cosine_rerank`, `none`).
        version_branch: Branche de version filtrée (`'v2'`, `'v3'` ou `'all'`).
        candidates_count: Nombre de candidats remontés par Meilisearch avant reranking.
    """

    chunks: list[RetrievedChunk]
    search_method: str = "hybrid+cosine_rerank"
    version_branch: str = "all"
    candidates_count: int = 0

    @property
    def max_cosine_score(self) -> float:
        """Retourne le meilleur score cosinus parmi les fragments retenus.

        Returns:
            Le `cosine_score` maximal, ou `0.0` si aucun fragment n'a été retourné.
        """
        return max((chunk.cosine_score for chunk in self.chunks), default=0.0)


def extract_version_branch(product_version: str) -> str:
    """Normalise une version produit détaillée en branche documentaire (`v2`, `v3` ou `all`).

    Args:
        product_version: Version exacte du client (ex: `'2.4.2'`, `'3.1.0'`, `'v2'`, `'all'`).

    Returns:
        La branche normalisée `'v2'`, `'v3'` ou `'all'`.

    Raises:
        ValueError: Si la chaîne est vide ou ne correspond ni à `v2`, ni à `v3`, ni à `all`.
    """
    cleaned = product_version.strip().lower()
    if not cleaned:
        raise ValueError("La version produit ne peut pas être vide.")
    if cleaned in {"all", "v2", "v3"}:
        return cleaned

    normalized = cleaned[1:] if cleaned.startswith("v") else cleaned
    if normalized == "2" or normalized.startswith("2."):
        return "v2"
    if normalized == "3" or normalized.startswith("3."):
        return "v3"

    raise ValueError(f"Branche de version produit non reconnue : '{product_version}'.")


def build_meili_version_filter(
    product_version: Optional[str],
    exclude_sources: Optional[list[str]] = None,
) -> Optional[str]:
    """Construit l'expression de filtre Meilisearch combinant version et exclusion de sources.

    Garantit l'étanchéité documentaire entre branches (`v2` vs `v3`) tout en incluant
    les documents transverses (`all`) et les lignes CSV ciblant la version exacte.

    Args:
        product_version: Version produit du client (ex: `'2.4.2'`) ou `None` sans filtre version.
        exclude_sources: Liste optionnelle de noms de sources à exclure (ex: `["known_issues.csv"]`).

    Returns:
        Expression de filtre compatible Meilisearch, ou `None` si aucune contrainte n'est active.

    Raises:
        ValueError: Si `product_version` est fourni mais vide ou non reconnu.
    """
    clauses: list[str] = []

    if product_version is not None:
        cleaned_version = product_version.strip()
        branch = extract_version_branch(cleaned_version)
        # Construction d'une liste ordonnée sans doublon : version exacte, branche et 'all'
        version_candidates: list[str] = []
        for candidate in (cleaned_version, branch, "all"):
            if candidate not in version_candidates:
                version_candidates.append(candidate)
        formatted_versions = ", ".join(f'"{val}"' for val in version_candidates)
        clauses.append(f"metadata.version IN [{formatted_versions}]")

    if exclude_sources:
        for source_name in exclude_sources:
            cleaned_source = source_name.strip()
            if cleaned_source:
                escaped_source = cleaned_source.replace('"', '\\"')
                clauses.append(f'source != "{escaped_source}"')

    if not clauses:
        return None
    return " AND ".join(clauses)


async def search_documents(query: str, k: int) -> Dict[str, Any]:
    """Recherche textuelle dans l'index Meilisearch des documents complets.

    Args:
        query: Texte de la requête support.
        k: Nombre maximal de documents à retourner.

    Returns:
        Dictionnaire contenant les résultats (`hits`, `total`, `index_used`, `search_method`).

    Raises:
        HTTPException: Erreur HTTP 422 si la requête est vide.
    """
    if not query.strip():
        raise HTTPException(422, "Requête ne peut pas être vide")

    active_settings = get_settings()
    index = meili_client.get_index(active_settings.MEILI_INDEX)
    res = index.search(
        query,
        {
            "limit": k,
            "attributesToRetrieve": ["*"],
            "attributesToHighlight": ["text", "content"],
        },
    )
    return {
        "hits": res["hits"],
        "total": res["estimatedTotalHits"],
        "index_used": "documents",
        "search_method": "text",
    }


async def search_chunks(
    query: str,
    k: int,
    use_embeddings: bool = True,
    product_version: Optional[str] = None,
    exclude_sources: Optional[list[str]] = None,
    query_vector: Optional[Sequence[float]] = None,
    retrieve_vectors: bool = True,
    show_ranking_score: bool = True,
) -> Dict[str, Any]:
    """Recherche des fragments dans Meilisearch en mode hybride avec repli textuel.

    Applique un filtrage strict par version produit et exclusion de sources lorsque
    spécifié, récupère éventuellement les vecteurs et scores natifs pour le reranking
    local, et bascule sur la recherche textuelle filtrée en cas d'indisponibilité TEI.

    Args:
        query: Question ou description du ticket support.
        k: Nombre maximal de fragments candidats à retourner.
        use_embeddings: Active la recherche hybride sémantique + lexicale si `True`.
        product_version: Version produit déployée chez le client pour le filtrage strict.
        exclude_sources: Sources documentaires à exclure des résultats Meilisearch.
        query_vector: Vecteur requête précalculé (évite un second appel TEI).
        retrieve_vectors: Demande à Meilisearch de renvoyer `_vectors` dans les hits.
        show_ranking_score: Demande à Meilisearch de renvoyer `_rankingScore`.

    Returns:
        Dictionnaire contenant `hits`, `total`, `index_used` et `search_method`.

    Raises:
        HTTPException: Erreur HTTP 422 si la requête est vide.
        ValueError: Si `product_version` est invalide.
    """
    if not query.strip():
        raise HTTPException(422, "Requête ne peut pas être vide")

    active_settings = get_settings()
    meili_filter = build_meili_version_filter(
        product_version=product_version,
        exclude_sources=exclude_sources,
    )

    try:
        chunks_index = meili_client.get_index(active_settings.CHUNKS_INDEX)

        if use_embeddings:
            try:
                active_vector: Optional[list[float]] = None
                if query_vector is not None:
                    active_vector = [float(coord) for coord in query_vector]
                else:
                    emb = await generate_embeddings([query], input_type="query")
                    if emb:
                        active_vector = [float(coord) for coord in emb[0]]

                if active_vector is not None:
                    hybrid_params: dict[str, Any] = {
                        "vector": active_vector,
                        "hybrid": {
                            "semanticRatio": active_settings.rag_semantic_ratio,
                            "embedder": "default",
                        },
                        "limit": k,
                        "attributesToRetrieve": ["*"],
                        "retrieveVectors": retrieve_vectors,
                        "showRankingScore": show_ranking_score,
                    }
                    if meili_filter is not None:
                        hybrid_params["filter"] = meili_filter

                    res = chunks_index.search(query, hybrid_params)
                    hits = res.get("hits", [])
                    return {
                        "hits": hits,
                        "total": res.get("estimatedTotalHits", len(hits)),
                        "index_used": "chunks",
                        "search_method": "hybrid",
                    }
            except Exception as exc:
                log_structured_event(
                    event="rag_vector_search_failed",
                    message="Échec de la recherche vectorielle, repli sur la recherche textuelle.",
                    level="WARNING",
                    extra_data={"error": str(exc)},
                )

        # Repli textuel préservant le filtre de version et les métadonnées de classement
        text_params: dict[str, Any] = {
            "limit": k,
            "attributesToRetrieve": ["*"],
            "attributesToHighlight": ["text", "content"],
            "showRankingScore": show_ranking_score,
        }
        if retrieve_vectors:
            text_params["retrieveVectors"] = True
        if meili_filter is not None:
            text_params["filter"] = meili_filter

        res = chunks_index.search(query, text_params)
        hits = res.get("hits", [])
        return {
            "hits": hits,
            "total": res.get("estimatedTotalHits", len(hits)),
            "index_used": "chunks",
            "search_method": "text",
        }
    except Exception as exc:
        log_structured_event(
            event="rag_search_failed",
            message="Recherche documentaire indisponible, aucun fragment renvoyé.",
            level="WARNING",
            extra_data={"error": str(exc)},
        )
        return {
            "hits": [],
            "total": 0,
            "index_used": "chunks",
            "search_method": "none",
        }


async def search_and_rerank_chunks(
    query: str,
    product_version: Optional[str],
    top_k: Optional[int] = None,
    candidates_limit: Optional[int] = None,
    max_per_document: Optional[int] = None,
    exclude_sources: Optional[list[str]] = None,
    query_vector: Optional[list[float]] = None,
    settings: Optional[Settings] = None,
) -> RetrievalResult:
    """Exécute la recherche Meilisearch filtrée puis le reranking cosinus local.

    Gère le mode nominal (vecteur requête + vecteurs `_vectors.default` des hits)
    ainsi que le mode dégradé sans vecteur (repli sur `_rankingScore`).

    Args:
        query: Texte du ticket ou de la question support.
        product_version: Version produit du client (ex: `'2.4.2'`, `'3.1.0'`) ou `None`.
        top_k: Nombre final de fragments conservés après reranking.
        candidates_limit: Nombre de candidats récupérés depuis Meilisearch avant reranking.
        max_per_document: Plafond de fragments conservés par document source.
        exclude_sources: Liste des sources Meilisearch à exclure du corpus documentaire.
        query_vector: Vecteur requête précalculé (optionnel, évite un appel TEI redondant).
        settings: Configuration `Settings` injectable (utilise `get_settings()` par défaut).

    Returns:
        Un objet `RetrievalResult` contenant les fragments rerankés et les métadonnées.

    Raises:
        ValueError: Si la requête est vide ou si `product_version` est invalide.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("La requête de recherche documentaire ne peut pas être vide.")

    active_settings = settings or get_settings()
    effective_top_k = top_k if top_k is not None else active_settings.rag_top_k
    effective_candidates_limit = (
        candidates_limit
        if candidates_limit is not None
        else active_settings.rag_candidates_limit
    )
    effective_max_per_doc = (
        max_per_document
        if max_per_document is not None
        else active_settings.rag_max_chunks_per_doc
    )
    version_branch = (
        extract_version_branch(product_version) if product_version is not None else "all"
    )

    # Réutilisation du vecteur fourni ou calcul unique fail-open via TEI
    active_query_vector: Optional[list[float]] = None
    if query_vector is not None:
        active_query_vector = [float(coord) for coord in query_vector]
    else:
        try:
            vectors = await generate_embeddings([cleaned_query], input_type="query")
            if vectors:
                active_query_vector = [float(coord) for coord in vectors[0]]
        except Exception as exc:
            log_structured_event(
                event="rag_query_embedding_failed",
                message="Échec de vectorisation de la requête, bascule en recherche textuelle.",
                level="WARNING",
                extra_data={"error": str(exc)},
            )
            active_query_vector = None

    raw_response = await search_chunks(
        query=cleaned_query,
        k=effective_candidates_limit,
        use_embeddings=active_query_vector is not None,
        product_version=product_version,
        exclude_sources=exclude_sources,
        query_vector=active_query_vector,
        retrieve_vectors=True,
        show_ranking_score=True,
    )

    hits = raw_response.get("hits", [])
    raw_method = str(raw_response.get("search_method", "none"))
    reranked_chunks = rerank_hits(
        query_vector=active_query_vector,
        hits=hits,
        top_k=effective_top_k,
        max_per_document=effective_max_per_doc,
    )

    final_method = (
        f"{raw_method}+cosine_rerank" if raw_method != "none" else "none"
    )
    return RetrievalResult(
        chunks=reranked_chunks,
        search_method=final_method,
        version_branch=version_branch,
        candidates_count=len(hits),
    )
