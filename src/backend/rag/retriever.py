"""Service de recherche hybride SQL (RRF), filtrage strict de version et cache Redis.

Ce module combine dans PostgreSQL :
- La recherche sémantique vectorielle (`embedding <=> :query_embedding` via `pgvector`).
- La recherche lexicale plein texte (`ts_rank_cd(fts_content, websearch_to_tsquery('french', ...))`).
- La fusion par Reciprocal Rank Fusion (RRF) avec étanchéité stricte `v2` / `v3` / `all`.
- La mise en cache Redis contextualisée par version de corpus et branche produit.
- Le reranking final par similarité cosinus via `rerank_by_cosine_similarity`.
"""

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Optional

from pgvector import Vector
import redis

from src.backend.core.config import Settings, get_settings
from src.backend.db.connection import get_db_connection
from src.backend.observability.logger import log_structured_event
from src.backend.rag.embeddings import EmbeddingsClient
from src.backend.rag.ingest import CORPUS_VERSION_REDIS_KEY
from src.backend.rag.reranker import RetrievedChunk, rerank_by_cosine_similarity


# Mots vides français/anglais et opérateurs logiques filtrés avant websearch_to_tsquery
_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "ai",
        "ainsi",
        "alors",
        "and",
        "apres",
        "après",
        "as",
        "au",
        "aucun",
        "aucune",
        "aux",
        "avant",
        "avec",
        "avoir",
        "bon",
        "car",
        "ce",
        "cela",
        "ces",
        "cet",
        "cette",
        "ceux",
        "chez",
        "comme",
        "comment",
        "dans",
        "de",
        "depuis",
        "des",
        "doit",
        "donc",
        "du",
        "elle",
        "elles",
        "en",
        "entre",
        "est",
        "et",
        "etaient",
        "etait",
        "ete",
        "etre",
        "être",
        "faire",
        "fait",
        "faut",
        "for",
        "from",
        "il",
        "ils",
        "into",
        "je",
        "la",
        "le",
        "les",
        "leur",
        "leurs",
        "lors",
        "lorsque",
        "ma",
        "mais",
        "me",
        "mes",
        "moi",
        "moins",
        "mon",
        "ne",
        "ni",
        "nos",
        "not",
        "notre",
        "nous",
        "on",
        "ont",
        "or",
        "ou",
        "où",
        "par",
        "pas",
        "plus",
        "pour",
        "pourquoi",
        "quand",
        "que",
        "quel",
        "quelle",
        "quelles",
        "quels",
        "qui",
        "quoi",
        "sa",
        "sans",
        "se",
        "ses",
        "si",
        "son",
        "sont",
        "sous",
        "sur",
        "ta",
        "tes",
        "the",
        "ton",
        "tous",
        "tout",
        "toute",
        "toutes",
        "tres",
        "très",
        "tu",
        "un",
        "une",
        "vers",
        "via",
        "vos",
        "votre",
        "vous",
        "with",
        "y",
    }
)

# Motif détectant les tokens techniques prioritaires (routes API, KI-xxx, ENV_VAR, PascalCase/camelCase)
_TECHNICAL_TOKEN_PATTERN = re.compile(
    r"(^/[a-zA-Z0-9_./-]+$|^[A-Za-z]+-\d+$|^[A-Z][A-Z0-9_]{2,}$|^[a-zA-Z]+_[a-zA-Z0-9_]+$|^[A-Za-z]*[a-z][A-Z][A-Za-z0-9]*$|^[a-z0-9]+\.[a-z0-9.]+$|^\d{3,5}$)"
)

# Requête SQL hybride RRF appliquant d'abord le filtre strict d'étanchéité de version
HYBRID_RRF_SEARCH_SQL: str = """
WITH filtered_chunks AS (
    SELECT
        id,
        document_id,
        source_file,
        product_version,
        title,
        chunk_index,
        content,
        embedding,
        fts_content
    FROM document_chunks
    WHERE product_version IN (%(version_branch)s, 'all')
),
semantic_search AS (
    SELECT
        id,
        1.0 - (embedding <=> %(query_embedding)s::vector) AS vector_score,
        ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_embedding)s::vector ASC, id ASC) AS vector_rank
    FROM filtered_chunks
    ORDER BY embedding <=> %(query_embedding)s::vector ASC, id ASC
    LIMIT %(candidates_limit)s
),
lexical_search AS (
    SELECT
        id,
        ts_rank_cd(fts_content, websearch_to_tsquery('french', %(fts_query)s)) AS fts_score,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(fts_content, websearch_to_tsquery('french', %(fts_query)s)) DESC, id ASC
        ) AS fts_rank
    FROM filtered_chunks
    WHERE %(fts_query)s <> ''
      AND fts_content @@ websearch_to_tsquery('french', %(fts_query)s)
    ORDER BY fts_score DESC, id ASC
    LIMIT %(candidates_limit)s
),
combined_candidates AS (
    SELECT
        COALESCE(s.id, l.id) AS id,
        COALESCE(s.vector_score, 0.0) AS vector_score,
        COALESCE(l.fts_score, 0.0) AS fts_score,
        s.vector_rank,
        l.fts_rank,
        (
            COALESCE(1.0 / (%(rrf_k)s + s.vector_rank), 0.0)
            + COALESCE(1.0 / (%(rrf_k)s + l.fts_rank), 0.0)
        ) AS rrf_score
    FROM semantic_search s
    FULL OUTER JOIN lexical_search l ON s.id = l.id
)
SELECT
    fc.id,
    fc.document_id,
    fc.source_file,
    fc.product_version,
    fc.title,
    fc.chunk_index,
    fc.content,
    fc.embedding,
    cc.vector_score,
    cc.fts_score,
    cc.vector_rank,
    cc.fts_rank,
    cc.rrf_score
FROM combined_candidates cc
JOIN filtered_chunks fc ON fc.id = cc.id
ORDER BY cc.rrf_score DESC, cc.vector_score DESC, fc.id ASC
LIMIT %(candidates_limit)s;
"""


@dataclass(frozen=True)
class RetrievalResult:
    """Résultat complet d'une recherche hybride RRF + reranking cosinus.

    Attributes:
        chunks: Liste finale ordonnée des Top-K `RetrievedChunk` rerankés.
        cache_hit: Indique si la réponse a été servie depuis le cache Redis.
        search_method: Nom de la stratégie de recherche exécutée.
        version_branch: Branche de version filtrée (`'v2'`, `'v3'` ou `'all'`).
        corpus_version: Numéro de version du corpus lu dans Redis.
        candidates_count: Nombre de candidats remontés par PostgreSQL avant reranking.
    """

    chunks: list[RetrievedChunk]
    cache_hit: bool
    search_method: str = "hybrid_rrf+cosine_rerank"
    version_branch: str = "all"
    corpus_version: int = 1
    candidates_count: int = 0

    @property
    def max_cosine_score(self) -> float:
        """Retourne le meilleur score de similarité cosinus parmi les chunks retenus.

        Returns:
            Le `cosine_score` maximal ou `0.0` si aucun chunk n'a été retourné.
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


def build_french_websearch_query(raw_query: str, max_tokens: int = 20) -> str:
    """Construit une requête `OR` sécurisée pour `websearch_to_tsquery('french', ...)`.

    Nettoie les opérateurs spéciaux susceptibles de perturber `websearch_to_tsquery`
    (guillemets, tirets initiaux de négation, ponctuation) et priorise les tokens
    techniques (`KI-xxx`, `/api/v2/export`, `SMTP_TLS`, `DataConnector`, ports)
    afin qu'un ticket verbeux reste rappelé en recherche lexicale.

    Args:
        raw_query: Texte brut du ticket ou de la question support.
        max_tokens: Nombre maximal de tokens retenus dans l'expression `OR`.

    Returns:
        Chaîne formatée `token1 OR token2 OR ...`, ou `""` si aucun token valide.
    """
    if not raw_query or not raw_query.strip():
        return ""

    # Remplacement des séparateurs hors '/', '-', '_', '.' pour préserver routes et codes
    sanitized = re.sub(r"[=\"'’`«»…→()\[\]{}<>:;?!,*+&|\\]+", " ", raw_query)

    technical_tokens: list[str] = []
    regular_tokens: list[str] = []
    seen_lower: set[str] = set()

    for raw_part in sanitized.split():
        # Retire les tirets en début/fin qui seraient interprétés comme négation websearch
        token = raw_part.strip(".-_")
        if raw_part.startswith("/") and len(raw_part.strip(".")) > 1:
            token = raw_part.rstrip(".-_")
            if not token.startswith("/"):
                token = "/" + token.lstrip("/")

        if not token or len(token) < 2:
            continue

        lowered = token.lower()
        if lowered in _FTS_STOPWORDS or lowered in seen_lower:
            continue

        seen_lower.add(lowered)
        if _TECHNICAL_TOKEN_PATTERN.match(token):
            technical_tokens.append(token)
        else:
            regular_tokens.append(token)

    selected = (technical_tokens + regular_tokens)[:max_tokens]
    return " OR ".join(selected)


def compute_search_cache_key(
    query: str,
    version_branch: str,
    top_k: int,
    corpus_version: int,
) -> str:
    """Calcule la clé de cache Redis contextualisée par version de corpus et branche produit.

    Args:
        query: Question brute de l'utilisateur.
        version_branch: Branche de version filtrée (`'v2'`, `'v3'` ou `'all'`).
        top_k: Nombre de passages finaux demandés.
        corpus_version: Époque courante du corpus dans Redis.

    Returns:
        Clé Redis au format `rag_search:v{epoch}:{branch}:{md5}:{top_k}`.
    """
    normalized_query = " ".join(query.strip().lower().split()).encode("utf-8")
    digest = hashlib.md5(normalized_query, usedforsecurity=False).hexdigest()
    return f"rag_search:v{corpus_version}:{version_branch}:{digest}:{top_k}"


def _coerce_embedding_list(raw_embedding: Any) -> Optional[list[float]]:
    """Convertit un vecteur pgvector (`Vector`, NumPy, chaîne ou séquence) en `list[float]`.

    Args:
        raw_embedding: Valeur lue depuis la colonne `embedding` de PostgreSQL.

    Returns:
        Liste de flottants ou `None` si le vecteur est absent.
    """
    if raw_embedding is None:
        return None
    if hasattr(raw_embedding, "to_list"):
        return [float(coord) for coord in raw_embedding.to_list()]
    if isinstance(raw_embedding, str):
        cleaned = raw_embedding.strip().strip("[]")
        return [float(coord) for coord in cleaned.split(",") if coord.strip()]
    return [float(coord) for coord in raw_embedding]


class HybridRetriever:
    """Moteur de recherche hybride SQL RRF + cache Redis + reranking cosinus."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embeddings_client: Optional[EmbeddingsClient] = None,
        redis_client: Optional[Any] = None,
        db_connection_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        """Initialise le retriever hybride avec ses dépendances injectables.

        Args:
            settings: Instance de configuration `Settings`.
            embeddings_client: Client d'embeddings 384d (optionnel).
            redis_client: Client Redis injectable pour les tests unitaires (optionnel).
            db_connection_factory: Fabrique de connexion PostgreSQL contextuelle (optionnelle).
        """
        self._settings = settings or get_settings()
        self._embeddings_client = embeddings_client or EmbeddingsClient(
            settings=self._settings,
            redis_client=redis_client,
        )
        self._injected_redis = redis_client
        self._db_connection_factory = db_connection_factory or (
            lambda: get_db_connection(self._settings.rag_database_url, register_pgvector=True)
        )

    def _get_redis_client(self) -> tuple[Any, bool]:
        """Retourne un client Redis et indique s'il doit être fermé en fin d'appel.

        Returns:
            Tuple `(client_redis, should_close)`.
        """
        if self._injected_redis is not None:
            return self._injected_redis, False
        client = redis.Redis.from_url(
            self._settings.redis_url,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
            decode_responses=True,
        )
        return client, True

    def _get_corpus_version(self) -> int:
        """Lit l'époque courante du corpus dans Redis en mode fail-open.

        Returns:
            Numéro entier de version du corpus (`1` par défaut si absent ou Redis KO).
        """
        client: Any = None
        should_close = False
        try:
            client, should_close = self._get_redis_client()
            raw_val = client.get(CORPUS_VERSION_REDIS_KEY)
            if raw_val is None:
                return 1
            if isinstance(raw_val, bytes):
                raw_val = raw_val.decode("utf-8")
            return int(raw_val)
        except Exception as exc:
            log_structured_event(
                event="redis_search_cache_warning",
                message=f"Lecture rag_corpus_version ignorée (fail-open) : {exc}",
                level="WARNING",
            )
            return 1
        finally:
            if should_close and client is not None:
                client.close()

    def _read_cached_search(
        self,
        cache_key: str,
    ) -> Optional[tuple[list[RetrievedChunk], int]]:
        """Tente de lire des résultats de recherche rerankés depuis Redis (sans vecteurs).

        Args:
            cache_key: Clé Redis contextualisée par version et requête.

        Returns:
            Tuple `(chunks, candidates_count)` si trouvé, sinon `None`.
        """
        client: Any = None
        should_close = False
        try:
            client, should_close = self._get_redis_client()
            raw_payload = client.get(cache_key)
            if raw_payload is None:
                return None
            if isinstance(raw_payload, bytes):
                raw_payload = raw_payload.decode("utf-8")
            parsed = json.loads(raw_payload)
            chunks = [
                RetrievedChunk.from_cache_dict(item)
                for item in parsed.get("chunks", [])
            ]
            candidates_count = int(parsed.get("candidates_count", len(chunks)))
            return chunks, candidates_count
        except Exception as exc:
            log_structured_event(
                event="redis_search_cache_warning",
                message=f"Lecture cache recherche Redis ignorée (fail-open) : {exc}",
                level="WARNING",
            )
            return None
        finally:
            if should_close and client is not None:
                client.close()

    def _write_cached_search(
        self,
        cache_key: str,
        chunks: list[RetrievedChunk],
        candidates_count: int,
    ) -> None:
        """Persiste dans Redis les résultats finaux rerankés sans vecteurs bruts 384d.

        Args:
            cache_key: Clé Redis cible.
            chunks: Liste finale des Top-K chunks rerankés.
            candidates_count: Nombre de candidats SQL évalués avant reranking.

        Returns:
            None.
        """
        client: Any = None
        should_close = False
        payload = {
            "candidates_count": int(candidates_count),
            "chunks": [chunk.to_cache_dict() for chunk in chunks],
        }
        try:
            client, should_close = self._get_redis_client()
            client.setex(
                cache_key,
                self._settings.redis_search_ttl_seconds,
                json.dumps(payload, ensure_ascii=False),
            )
        except Exception as exc:
            log_structured_event(
                event="redis_search_cache_warning",
                message=f"Écriture cache recherche Redis ignorée (fail-open) : {exc}",
                level="WARNING",
            )
        finally:
            if should_close and client is not None:
                client.close()

    def _query_hybrid_rrf_candidates(
        self,
        query_embedding: list[float],
        fts_query: str,
        version_branch: str,
        candidates_limit: int,
    ) -> list[RetrievedChunk]:
        """Exécute la requête CTE SQL RRF dans PostgreSQL avec filtrage strict de version.

        Args:
            query_embedding: Vecteur 384d de la requête support.
            fts_query: Expression `OR` sécurisée pour `websearch_to_tsquery('french', ...)`.
            version_branch: Branche cible (`'v2'`, `'v3'` ou `'all'`).
            candidates_limit: Nombre maximal de candidats remontés avant reranking.

        Returns:
            Liste des `RetrievedChunk` candidats portant vecteurs, rangs et scores RRF.
        """
        params = {
            "version_branch": version_branch,
            "query_embedding": Vector(query_embedding),
            "fts_query": fts_query,
            "candidates_limit": candidates_limit,
            "rrf_k": self._settings.rag_rrf_k,
        }

        with self._db_connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(HYBRID_RRF_SEARCH_SQL, params)
                rows = cur.fetchall()

        candidates: list[RetrievedChunk] = []
        for row in rows:
            (
                chunk_id,
                document_id,
                source_file,
                prod_version,
                title,
                chunk_index,
                content,
                raw_embedding,
                vector_score,
                fts_score,
                vector_rank,
                fts_rank,
                rrf_score,
            ) = row
            candidates.append(
                RetrievedChunk(
                    id=int(chunk_id),
                    document_id=str(document_id),
                    source_file=str(source_file),
                    product_version=str(prod_version),
                    title=str(title),
                    chunk_index=int(chunk_index),
                    content=str(content),
                    rrf_score=float(rrf_score),
                    cosine_score=0.0,
                    vector_score=float(vector_score),
                    fts_score=float(fts_score),
                    vector_rank=int(vector_rank) if vector_rank is not None else None,
                    fts_rank=int(fts_rank) if fts_rank is not None else None,
                    embedding=_coerce_embedding_list(raw_embedding),
                )
            )
        return candidates

    def search(
        self,
        query: str,
        product_version: str,
        top_k: Optional[int] = None,
        candidates_limit: Optional[int] = None,
    ) -> RetrievalResult:
        """Recherche les chunks pertinents par RRF hybride, étanchéité v2/v3 et reranking cosinus.

        Args:
            query: Question ou description de symptôme soumise au support.
            product_version: Version déployée chez le client (ex: `'2.4.2'`, `'3.1.0'`).
            top_k: Nombre final de chunks retournés après reranking (`Settings.rag_top_k` par défaut).
            candidates_limit: Nombre de candidats SQL RRF avant reranking (`Settings.rag_candidates_limit`).

        Returns:
            Un objet `RetrievalResult` contenant les Top-K chunks, les scores et l'état cache.

        Raises:
            ValueError: Si la requête est vide ou la version produit non reconnue.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("La requête de recherche documentaire ne peut pas être vide.")

        effective_top_k = top_k if top_k is not None else self._settings.rag_top_k
        effective_candidates_limit = (
            candidates_limit
            if candidates_limit is not None
            else self._settings.rag_candidates_limit
        )
        version_branch = extract_version_branch(product_version)
        corpus_version = self._get_corpus_version()
        cache_key = compute_search_cache_key(
            query=cleaned_query,
            version_branch=version_branch,
            top_k=effective_top_k,
            corpus_version=corpus_version,
        )

        # 1. Consultation du cache Redis contextualisé par version de corpus et branche produit
        cached = self._read_cached_search(cache_key)
        if cached is not None:
            cached_chunks, cached_candidates_count = cached
            return RetrievalResult(
                chunks=cached_chunks,
                cache_hit=True,
                search_method="hybrid_rrf+cosine_rerank",
                version_branch=version_branch,
                corpus_version=corpus_version,
                candidates_count=cached_candidates_count,
            )

        # 2. Vectorisation de la requête (avec cache embeddings Redis) et préparation FTS
        embed_result = self._embeddings_client.embed_texts([cleaned_query])
        query_embedding = embed_result.embeddings[0]
        fts_query = build_french_websearch_query(cleaned_query)

        # 3. Recherche hybride SQL (pgvector + ts_rank_cd + RRF) filtrée sur la branche
        candidates = self._query_hybrid_rrf_candidates(
            query_embedding=query_embedding,
            fts_query=fts_query,
            version_branch=version_branch,
            candidates_limit=effective_candidates_limit,
        )

        # 4. Reranking local par similarité cosinus sans aucun appel HTTP supplémentaire
        reranked_chunks = rerank_by_cosine_similarity(
            query_embedding=query_embedding,
            candidates=candidates,
            top_k=effective_top_k,
        )

        # 5. Mise en cache légère des résultats rerankés (sans vecteurs 384d)
        self._write_cached_search(
            cache_key=cache_key,
            chunks=reranked_chunks,
            candidates_count=len(candidates),
        )

        return RetrievalResult(
            chunks=reranked_chunks,
            cache_hit=False,
            search_method="hybrid_rrf+cosine_rerank",
            version_branch=version_branch,
            corpus_version=corpus_version,
            candidates_count=len(candidates),
        )
