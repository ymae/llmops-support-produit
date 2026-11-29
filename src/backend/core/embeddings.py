"""Génération des embeddings de la chaîne RAG via LiteLLM Proxy (serveur TEI).

La mise en cache dans Redis est assurée par LiteLLM Proxy
(voir `litellm/config.yaml`), il n'y a donc pas de cache dans ce module.
"""

from typing import List, Literal

import httpx

from src.backend.core.config import settings
from src.backend.observability.logger import log_structured_event

MAX_BATCH_SIZE = 32  # TEI rejette les requêtes de plus de 32 entrées


async def generate_embeddings(
    texts: List[str],
    input_type: Literal["passage", "query"] = "passage",
) -> List[List[float]]:
    """Calcule un vecteur par texte, dans le même ordre que l'entrée.

    Args:
        texts: Textes à vectoriser.
        input_type: `passage` pour les fragments indexés, `query` pour une
            question. Les modèles E5 attendent ce préfixe devant chaque texte.

    Returns:
        La liste des vecteurs, de même longueur que `texts`.

    Raises:
        httpx.HTTPError: Si la requête vers LiteLLM Proxy échoue.
        ValueError: Si le nombre de vecteurs reçus ne correspond pas au lot envoyé.
    """
    url = f"{settings.litellm_proxy_url.rstrip('/')}/embeddings"
    headers = {"Authorization": f"Bearer {settings.litellm_master_key}"}
    vectors: List[List[float]] = []

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            # Découpage en lots
            for start in range(0, len(texts), MAX_BATCH_SIZE):
                batch = [f"{input_type}: {text}" for text in texts[start:start + MAX_BATCH_SIZE]]
                response = await client.post(
                    url,
                    json={"model": settings.EMBEDDING_MODEL_NAME, "input": batch},
                    headers=headers,
                )
                response.raise_for_status()
                data = response.json().get("data", [])
                if len(data) != len(batch):
                    raise ValueError(f"{len(data)} vecteurs reçus pour {len(batch)} textes.")
                # Remise dans l'ordre des entrées
                data.sort(key=lambda item: item.get("index", 0))
                vectors.extend(item["embedding"] for item in data)
    except (httpx.HTTPError, ValueError) as exc:
        log_structured_event(
            event="embedding_error",
            message="Échec de la génération des embeddings.",
            level="ERROR",
            extra_data={"error": str(exc), "texts_count": len(texts)},
        )
        raise

    return vectors
