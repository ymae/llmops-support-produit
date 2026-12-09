"""Reranker par similarité cosinus en Python (`numpy`) pour les candidats RRF.

Ce module réordonne localement les passages documentaires remontés par la recherche
hybride SQL (RRF) en exploitant directement les vecteurs stockés dans PostgreSQL,
sans déclencher d'appel HTTP supplémentaire vers le service d'embeddings.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class RetrievedChunk:
    """Représentation immuable d'un chunk documentaire récupéré et scoré par le RAG.

    Attributes:
        id: Identifiant primaire du chunk dans la table `document_chunks`.
        document_id: Identifiant du document source (nom sans extension).
        source_file: Nom du fichier Markdown source.
        product_version: Branche de version (`'v2'`, `'v3'` ou `'all'`).
        title: Fil d'Ariane des sections Markdown du chunk.
        chunk_index: Position ordinale du chunk dans son document.
        content: Texte du chunk préfixé par son fil d'Ariane.
        rrf_score: Score de fusion hybride Reciprocal Rank Fusion calculé en SQL.
        cosine_score: Similarité cosinus exacte recalculée par le reranker Python.
        vector_score: Similarité vectorielle SQL issue de pgvector (`1 - distance`).
        fts_score: Score lexical PostgreSQL `ts_rank_cd`.
        vector_rank: Rang du chunk dans la branche sémantique SQL (ou `None`).
        fts_rank: Rang du chunk dans la branche plein texte SQL (ou `None`).
        embedding: Vecteur brut transitoire issu de PostgreSQL (jamais mis en cache Redis).
    """

    id: int
    document_id: str
    source_file: str
    product_version: str
    title: str
    chunk_index: int
    content: str
    rrf_score: float
    cosine_score: float = 0.0
    vector_score: float = 0.0
    fts_score: float = 0.0
    vector_rank: Optional[int] = None
    fts_rank: Optional[int] = None
    embedding: Optional[list[float]] = None

    def to_cache_dict(self) -> dict[str, Any]:
        """Sérialise le chunk pour le cache Redis en excluant le vecteur brut 384d.

        Returns:
            Dictionnaire léger contenant les métadonnées textuelles et tous les scores.
        """
        return {
            "id": int(self.id),
            "document_id": self.document_id,
            "source_file": self.source_file,
            "product_version": self.product_version,
            "title": self.title,
            "chunk_index": int(self.chunk_index),
            "content": self.content,
            "rrf_score": float(self.rrf_score),
            "cosine_score": float(self.cosine_score),
            "vector_score": float(self.vector_score),
            "fts_score": float(self.fts_score),
            "vector_rank": int(self.vector_rank) if self.vector_rank is not None else None,
            "fts_rank": int(self.fts_rank) if self.fts_rank is not None else None,
        }

    @classmethod
    def from_cache_dict(cls, payload: dict[str, Any]) -> "RetrievedChunk":
        """Reconstruit un `RetrievedChunk` depuis une entrée JSON légère du cache Redis.

        Args:
            payload: Dictionnaire désérialisé depuis Redis.

        Returns:
            Une instance `RetrievedChunk` avec `embedding=None`.
        """
        return cls(
            id=int(payload["id"]),
            document_id=str(payload["document_id"]),
            source_file=str(payload["source_file"]),
            product_version=str(payload["product_version"]),
            title=str(payload["title"]),
            chunk_index=int(payload["chunk_index"]),
            content=str(payload["content"]),
            rrf_score=float(payload["rrf_score"]),
            cosine_score=float(payload.get("cosine_score", 0.0)),
            vector_score=float(payload.get("vector_score", 0.0)),
            fts_score=float(payload.get("fts_score", 0.0)),
            vector_rank=(
                int(payload["vector_rank"])
                if payload.get("vector_rank") is not None
                else None
            ),
            fts_rank=(
                int(payload["fts_rank"])
                if payload.get("fts_rank") is not None
                else None
            ),
            embedding=None,
        )


def compute_cosine_similarity(
    query_vector: Sequence[float] | np.ndarray,
    candidate_vector: Sequence[float] | np.ndarray,
) -> float:
    """Calcule la similarité cosinus exacte entre deux vecteurs avec garde-fou norme nulle.

    Args:
        query_vector: Vecteur d'embedding de la question utilisateur.
        candidate_vector: Vecteur d'embedding du chunk candidat.

    Returns:
        Score de similarité cosinus borné dans `[-1.0, 1.0]` (`0.0` si norme nulle).

    Raises:
        ValueError: Si les vecteurs sont vides ou de dimensions incompatibles.
    """
    q_arr = np.asarray(query_vector, dtype=np.float64)
    c_arr = np.asarray(candidate_vector, dtype=np.float64)

    if q_arr.ndim != 1 or c_arr.ndim != 1 or q_arr.size == 0 or c_arr.size == 0:
        raise ValueError("Les vecteurs doivent être des tableaux 1D non vides.")
    if q_arr.shape != c_arr.shape:
        raise ValueError(
            f"Dimensions vectorielles incompatibles pour le calcul cosinus : "
            f"{q_arr.shape[0]} != {c_arr.shape[0]}."
        )

    norm_q = float(np.linalg.norm(q_arr))
    norm_c = float(np.linalg.norm(c_arr))
    # Garde-fou numérique évitant toute division par zéro ou valeur NaN
    if norm_q == 0.0 or norm_c == 0.0:
        return 0.0

    raw_cosine = float(np.dot(q_arr, c_arr) / (norm_q * norm_c))
    return float(np.clip(raw_cosine, -1.0, 1.0))


def rerank_by_cosine_similarity(
    query_embedding: Sequence[float] | np.ndarray,
    candidates: Sequence[RetrievedChunk],
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Réordonne les candidats RRF par similarité cosinus et sélectionne le Top-K final.

    Exploite exclusivement les vecteurs déjà extraits de PostgreSQL puis retire le
    champ `embedding` des objets retournés afin d'alléger la mémoire et le cache Redis.

    Args:
        query_embedding: Vecteur 384d de la requête support.
        candidates: Liste de candidats remontés par la recherche hybride SQL RRF.
        top_k: Nombre maximal de passages à retenir.

    Returns:
        Liste ordonnée des `top_k` meilleurs `RetrievedChunk` avec `cosine_score` calculé.

    Raises:
        ValueError: Si `top_k < 0` ou si les dimensions vectorielles divergent.
    """
    if top_k < 0:
        raise ValueError("Le paramètre 'top_k' doit être positif ou nul.")
    if top_k == 0 or not candidates:
        return []

    scored_candidates: list[RetrievedChunk] = []
    for candidate in candidates:
        if candidate.embedding is not None:
            cosine_score = compute_cosine_similarity(query_embedding, candidate.embedding)
        else:
            cosine_score = float(candidate.vector_score)

        # Libère explicitement le vecteur brut 384d après le calcul de similarité
        scored_candidates.append(
            replace(
                candidate,
                cosine_score=cosine_score,
                embedding=None,
            )
        )

    # Tri déterministe : similarité cosinus décroissante, puis score RRF, puis id croissant
    scored_candidates.sort(
        key=lambda item: (-item.cosine_score, -item.rrf_score, item.id)
    )
    return scored_candidates[:top_k]
