"""Client d'embeddings vectoriels par lots (<= 32) avec mise en cache Redis.

Ce module interroge l'alias `nexus-embeddings` exposé par `litellm-proxy` par lots
d'au plus 32 textes et met en cache chaque vecteur sous la clé `embedding:{md5}`
dans Redis (avec tolérance aux pannes fail-open).
"""

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Optional

import httpx
import redis

from src.backend.core.config import Settings, get_settings
from src.backend.observability.logger import log_structured_event


# Plafond strict imposé par la spécification RAGOps pour les appels par lots
MAX_EMBEDDING_BATCH_SIZE: int = 32


@dataclass(frozen=True)
class EmbeddingBatchResult:
    """Résultat agrégé d'un calcul d'embeddings avec statistiques de cache Redis.

    Attributes:
        embeddings: Liste ordonnée des vecteurs de dimension 384 alignée sur l'entrée.
        cache_hits: Nombre de textes servis directement depuis le cache Redis.
        cache_misses: Nombre de textes ayant nécessité un calcul (hors cache).
        batches_count: Nombre d'appels HTTP par lots effectués vers LiteLLM Proxy.
    """

    embeddings: list[list[float]]
    cache_hits: int
    cache_misses: int
    batches_count: int


def compute_embedding_cache_key(text: str) -> str:
    """Calcule la clé de cache Redis déterministe `embedding:{md5}` pour un texte.

    Args:
        text: Contenu textuel à vectoriser.

    Returns:
        Clé Redis au format `embedding:<empreinte_md5_hex>`.
    """
    normalized = text.strip().encode("utf-8")
    digest = hashlib.md5(normalized, usedforsecurity=False).hexdigest()
    return f"embedding:{digest}"


class EmbeddingsClient:
    """Client HTTP/Redis générant des vecteurs d'embeddings de dimension 384 via LiteLLM."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        redis_client: Optional[Any] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        """Initialise le client d'embeddings avec configuration et dépendances injectables.

        Args:
            settings: Instance de configuration `Settings`. Utilise `get_settings()` si omis.
            redis_client: Client Redis optionnel (pratique pour l'isolation des tests).
            http_client: Client HTTP `httpx.Client` optionnel (pratique pour les tests).
        """
        self._settings = settings or get_settings()
        self._injected_redis = redis_client
        self._injected_http = http_client

    def _get_redis_client(self) -> tuple[Any, bool]:
        """Retourne un client Redis et indique s'il doit être fermé après usage.

        Returns:
            Un tuple `(client_redis, should_close)`.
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

    def _read_cached_vectors(
        self,
        cache_keys: list[str],
    ) -> list[Optional[list[float]]]:
        """Lit en masse les vecteurs déjà présents dans Redis en mode fail-open.

        Args:
            cache_keys: Liste ordonnée des clés `embedding:{md5}` à rechercher.

        Returns:
            Liste de même longueur contenant les vecteurs valides ou `None` en cas de miss.
        """
        if not cache_keys:
            return []

        client: Any = None
        should_close = False
        expected_dim = self._settings.embedding_dimension
        results: list[Optional[list[float]]] = [None] * len(cache_keys)

        try:
            client, should_close = self._get_redis_client()
            raw_values = client.mget(cache_keys)
            for idx, raw_item in enumerate(raw_values):
                if raw_item is None:
                    continue
                if isinstance(raw_item, bytes):
                    raw_item = raw_item.decode("utf-8")
                parsed = json.loads(raw_item)
                if isinstance(parsed, list) and len(parsed) == expected_dim:
                    results[idx] = [float(coord) for coord in parsed]
        except Exception as exc:
            # Tolérance aux pannes : une indisponibilité Redis ne bloque jamais l'ingestion ni le chat
            log_structured_event(
                event="redis_embedding_cache_warning",
                message=f"Lecture cache embeddings Redis ignorée (fail-open) : {exc}",
                level="WARNING",
            )
        finally:
            if should_close and client is not None:
                client.close()

        return results

    def _write_cached_vectors(self, key_to_vector: dict[str, list[float]]) -> None:
        """Écrit les nouveaux vecteurs calculés dans Redis avec TTL configurable.

        Args:
            key_to_vector: Correspondance `{clé_redis: vecteur_384d}` à persister.

        Returns:
            None.
        """
        if not key_to_vector:
            return

        client: Any = None
        should_close = False
        ttl_seconds = self._settings.redis_embedding_ttl_seconds

        try:
            client, should_close = self._get_redis_client()
            pipe = client.pipeline()
            for cache_key, vector in key_to_vector.items():
                pipe.setex(cache_key, ttl_seconds, json.dumps(vector))
            pipe.execute()
        except Exception as exc:
            log_structured_event(
                event="redis_embedding_cache_warning",
                message=f"Écriture cache embeddings Redis ignorée (fail-open) : {exc}",
                level="WARNING",
            )
        finally:
            if should_close and client is not None:
                client.close()

    def _request_embedding_batch(self, batch_texts: list[str]) -> list[list[float]]:
        """Envoie un lot borné (<= 32 textes) à LiteLLM Proxy sur `/v1/embeddings`.

        Args:
            batch_texts: Liste de textes à vectoriser (1 <= len <= 32).

        Returns:
            Liste ordonnée des vecteurs de dimension `embedding_dimension`.

        Raises:
            httpx.HTTPStatusError: Si LiteLLM Proxy ou `embeddings-service` renvoie une erreur HTTP.
            httpx.RequestError: Si la passerelle LiteLLM est injoignable.
            ValueError: Si la réponse ne contient pas la dimension vectorielle attendue.
        """
        endpoint_url = f"{self._settings.litellm_proxy_url.rstrip('/')}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._settings.litellm_master_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._settings.litellm_embedding_model_name,
            "input": batch_texts,
        }

        if self._injected_http is not None:
            response = self._injected_http.post(endpoint_url, headers=headers, json=payload)
        else:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(endpoint_url, headers=headers, json=payload)

        response.raise_for_status()
        body = response.json()
        raw_items = sorted(body.get("data", []), key=lambda item: int(item.get("index", 0)))

        if len(raw_items) != len(batch_texts):
            raise ValueError(
                f"Nombre d'embeddings retourné incohérent : attendu {len(batch_texts)}, "
                f"obtenu {len(raw_items)}."
            )

        expected_dim = self._settings.embedding_dimension
        vectors: list[list[float]] = []
        for idx, item in enumerate(raw_items):
            raw_vector = item.get("embedding", [])
            if len(raw_vector) != expected_dim:
                raise ValueError(
                    f"Dimension invalide à l'index {idx} : attendu {expected_dim}, "
                    f"obtenu {len(raw_vector)}."
                )
            vectors.append([float(coord) for coord in raw_vector])

        return vectors

    def embed_texts(self, texts: list[str]) -> EmbeddingBatchResult:
        """Vectorise une liste de textes en exploitant le cache Redis et des lots <= 32.

        Args:
            texts: Liste des textes non vides à convertir en vecteurs 384d.

        Returns:
            Un `EmbeddingBatchResult` contenant les vecteurs et les métriques de cache.

        Raises:
            ValueError: Si l'un des textes fournis est vide après nettoyage.
            httpx.HTTPError: Si l'appel réseau vers `litellm-proxy` échoue.
        """
        if not texts:
            return EmbeddingBatchResult(
                embeddings=[],
                cache_hits=0,
                cache_misses=0,
                batches_count=0,
            )

        normalized_texts = [text.strip() for text in texts]
        if any(not text for text in normalized_texts):
            raise ValueError("Impossible de calculer un embedding sur un texte vide.")

        cache_keys = [compute_embedding_cache_key(text) for text in normalized_texts]
        cached_vectors = self._read_cached_vectors(cache_keys)

        resolved: list[Optional[list[float]]] = list(cached_vectors)
        cache_hits = 0
        cache_misses = 0
        # Déduplication locale des misses pour ne pas calculer deux fois un même texte
        unique_miss_keys: list[str] = []
        unique_miss_texts: list[str] = []
        key_to_miss_indices: dict[str, list[int]] = {}

        for idx, vector in enumerate(cached_vectors):
            if vector is not None:
                cache_hits += 1
                continue
            cache_misses += 1
            key = cache_keys[idx]
            if key not in key_to_miss_indices:
                key_to_miss_indices[key] = []
                unique_miss_keys.append(key)
                unique_miss_texts.append(normalized_texts[idx])
            key_to_miss_indices[key].append(idx)

        batch_size = max(1, min(self._settings.embedding_batch_size, MAX_EMBEDDING_BATCH_SIZE))
        batches_count = 0
        newly_computed: dict[str, list[float]] = {}

        # Découpage strict en lots de taille <= 32 textes
        for start in range(0, len(unique_miss_texts), batch_size):
            batch_texts = unique_miss_texts[start : start + batch_size]
            batch_keys = unique_miss_keys[start : start + batch_size]
            batch_vectors = self._request_embedding_batch(batch_texts)
            batches_count += 1

            for key, vector in zip(batch_keys, batch_vectors, strict=True):
                newly_computed[key] = vector
                for target_idx in key_to_miss_indices[key]:
                    resolved[target_idx] = vector

        self._write_cached_vectors(newly_computed)

        final_vectors = [vec for vec in resolved if vec is not None]
        if len(final_vectors) != len(texts):
            raise RuntimeError("Certains vecteurs d'embeddings n'ont pas pu être résolus.")

        return EmbeddingBatchResult(
            embeddings=final_vectors,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            batches_count=batches_count,
        )
