"""Reranker par similarité cosinus en Python (`numpy`) pour les fragments Meilisearch.

Ce module réordonne localement les passages documentaires retournés par Meilisearch
en exploitant les vecteurs récupérés (`_vectors.default`) lorsque disponibles, ou
en se repliant sur le score de classement natif Meilisearch (`_rankingScore`).
Il garantit également la diversité documentaire via un plafond par `document_id`
et n'expose jamais les vecteurs bruts dans les objets `RetrievedChunk`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class RetrievedChunk:
    """Représentation immuable d'un fragment documentaire récupéré et scoré.

    Attributes:
        id: Identifiant unique du fragment dans l'index Meilisearch.
        document_id: Identifiant du document source parent.
        source: Nom du fichier ou de la source documentaire d'origine.
        title: Fil d'Ariane des sections Markdown ou titre du document.
        chunk_index: Position ordinale du fragment dans son document.
        content: Texte intégral du fragment documentaire.
        version: Métadonnée de version associée (`'v2'`, `'v3'`, `'all'` ou liste).
        meili_ranking_score: Score natif `_rankingScore` retourné par Meilisearch.
        cosine_score: Similarité cosinus exacte recalculée ou score de repli.
    """

    id: str
    document_id: str
    source: str
    title: str
    chunk_index: int
    content: str
    version: Any
    meili_ranking_score: float = 0.0
    cosine_score: float = 0.0


def compute_cosine_similarity(
    query_vector: Sequence[float] | np.ndarray,
    candidate_vector: Sequence[float] | np.ndarray,
) -> float:
    """Calcule la similarité cosinus exacte entre deux vecteurs avec garde-fou norme nulle.

    Args:
        query_vector: Vecteur d'embedding de la requête support.
        candidate_vector: Vecteur d'embedding du fragment candidat.

    Returns:
        Score de similarité cosinus borné dans `[-1.0, 1.0]` (`0.0` si norme nulle).

    Raises:
        ValueError: Si les vecteurs ne sont pas des tableaux 1D non vides ou ont
            des dimensions incompatibles.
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


def extract_hit_vector(hit: dict[str, Any]) -> Optional[list[float]]:
    """Extrait le vecteur d'embedding par défaut d'un résultat Meilisearch.

    Lit `hit.get("_vectors", {}).get("default")` en prenant en charge à la fois
    le format liste directe `[float, ...]` et le format structuré Meilisearch
    `{"embeddings": [[float, ...]]}`.

    Args:
        hit: Dictionnaire brut d'un document retourné par Meilisearch.

    Returns:
        Liste de flottants du vecteur `default`, ou `None` si absent ou invalide.
    """
    vectors = hit.get("_vectors")
    if not isinstance(vectors, dict):
        return None

    default_entry = vectors.get("default")
    if isinstance(default_entry, dict):
        # Prise en charge du format Meilisearch récent encapsulant les vecteurs sous "embeddings"
        embeddings = default_entry.get("embeddings")
        if (
            isinstance(embeddings, list)
            and embeddings
            and isinstance(embeddings[0], (list, tuple, np.ndarray))
        ):
            default_entry = embeddings[0]
        else:
            return None

    if not isinstance(default_entry, (list, tuple, np.ndarray)):
        return None
    if len(default_entry) == 0:
        return None

    return [float(value) for value in default_entry]


def rerank_hits(
    query_vector: Optional[Sequence[float]],
    hits: Sequence[dict[str, Any]],
    top_k: int = 5,
    max_per_document: int = 2,
) -> list[RetrievedChunk]:
    """Réordonne les fragments Meilisearch par similarité cosinus et diversité documentaire.

    Calcule le `cosine_score` exact lorsque le vecteur requête et celui du fragment
    sont présents ; à défaut, se replie sur le `_rankingScore` natif de Meilisearch.
    Trie ensuite les candidats par `(-cosine_score, -meili_ranking_score, id)` et
    applique le plafond `max_per_document` par `document_id` jusqu'à `top_k` sans
    jamais stocker de vecteur brut.

    Args:
        query_vector: Vecteur d'embedding de la requête (ou `None` en mode dégradé).
        hits: Séquence de dictionnaires retournés par Meilisearch.
        top_k: Nombre maximal de fragments à retourner.
        max_per_document: Nombre maximal de fragments retenus par `document_id`.

    Returns:
        Liste ordonnée d'au plus `top_k` instances immuables `RetrievedChunk`.

    Raises:
        ValueError: Si `top_k < 0`, `max_per_document <= 0` ou si les dimensions
            vectorielles sont incompatibles.
    """
    if top_k < 0:
        raise ValueError("Le paramètre 'top_k' doit être positif ou nul.")
    if max_per_document <= 0:
        raise ValueError("Le paramètre 'max_per_document' doit être strictement positif.")
    if top_k == 0 or not hits:
        return []

    scored_chunks: list[RetrievedChunk] = []
    for hit in hits:
        metadata = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
        chunk_id = str(hit.get("id", ""))
        document_id = str(hit.get("document_id", "unknown"))
        source = str(hit.get("source") or metadata.get("source") or document_id)
        title = str(hit.get("title") or metadata.get("title") or chunk_id)
        chunk_index = int(hit.get("chunk_index", 0))
        content = str(hit.get("content") or hit.get("text") or "")
        version = metadata.get("version", hit.get("version", "all"))
        meili_ranking_score = float(hit.get("_rankingScore") or 0.0)

        hit_vector = extract_hit_vector(hit)
        # Calcul exact de la similarité cosinus si les deux vecteurs sont disponibles
        if query_vector is not None and hit_vector is not None:
            cosine_score = compute_cosine_similarity(query_vector, hit_vector)
        else:
            # Repli sur le score natif Meilisearch lorsque les vecteurs sont indisponibles
            cosine_score = meili_ranking_score

        # Aucun vecteur brut n'est conservé dans RetrievedChunk afin d'alléger la mémoire
        scored_chunks.append(
            RetrievedChunk(
                id=chunk_id,
                document_id=document_id,
                source=source,
                title=title,
                chunk_index=chunk_index,
                content=content,
                version=version,
                meili_ranking_score=meili_ranking_score,
                cosine_score=cosine_score,
            )
        )

    # Tri déterministe : similarité cosinus décroissante, puis score Meilisearch, puis id
    scored_chunks.sort(
        key=lambda item: (-item.cosine_score, -item.meili_ranking_score, item.id)
    )

    selected: list[RetrievedChunk] = []
    per_document_counts: dict[str, int] = {}
    for chunk in scored_chunks:
        current_count = per_document_counts.get(chunk.document_id, 0)
        # Plafonnement du nombre de fragments issus d'un même document source
        if current_count >= max_per_document:
            continue
        selected.append(chunk)
        per_document_counts[chunk.document_id] = current_count + 1
        if len(selected) >= top_k:
            break

    return selected
