"""Microservice local d'embeddings vectoriels compatible OpenAI (384 dimensions).

Ce service embarque `FastEmbed` (ONNX Runtime natif ARM64 et AMD64) avec le modèle
multilingue `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` afin de
vectoriser les chunks documentaires et les requêtes support sans appel cloud externe.
"""

from contextlib import asynccontextmanager
import os
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, status
from fastembed import TextEmbedding
from pydantic import BaseModel, Field, field_validator


# Paramètres lus depuis l'environnement avec valeurs par défaut conformes au corpus V2
DEFAULT_MODEL_NAME: str = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
DEFAULT_EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "384"))
DEFAULT_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
DEFAULT_CACHE_PATH: str = os.getenv("FASTEMBED_CACHE_PATH", "/app/.cache")


class EmbeddingRequest(BaseModel):
    """Contrat d'entrée compatible OpenAI pour la route `POST /v1/embeddings`.

    Attributes:
        input: Texte unique ou liste non vide de textes à vectoriser.
        model: Nom optionnel du modèle demandé par le client ou LiteLLM Proxy.
    """

    input: str | list[str] = Field(
        ...,
        description="Texte unique ou liste de textes à convertir en vecteurs d'embeddings.",
    )
    model: Optional[str] = Field(
        default=None,
        description="Nom ou alias du modèle demandé par l'appelant.",
    )

    @field_validator("input")
    @classmethod
    def validate_non_empty_input(cls, value: str | list[str]) -> str | list[str]:
        """Vérifie que l'entrée contient au moins un texte non vide à vectoriser.

        Args:
            value: Chaîne unique ou liste de chaînes fournie dans le payload JSON.

        Returns:
            La valeur d'entrée validée.

        Raises:
            ValueError: Si la chaîne est vide ou si la liste ne contient aucun élément valide.
        """
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("Le champ 'input' ne peut pas être une chaîne vide.")
            return value

        if not value or any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("La liste 'input' doit contenir au moins un texte non vide.")
        return value


class EmbeddingDataItem(BaseModel):
    """Élément unitaire d'embedding retourné au format OpenAI.

    Attributes:
        object: Type d'objet retourné (`"embedding"`).
        index: Position du texte dans le lot d'entrée.
        embedding: Vecteur normalisé de flottants de dimension 384.
    """

    object: str = "embedding"
    index: int
    embedding: list[float]


class EmbeddingUsage(BaseModel):
    """Statistiques d'utilisation associées au calcul d'embeddings.

    Attributes:
        prompt_tokens: Estimation du nombre de tokens traités en entrée.
        total_tokens: Total des tokens traités pour la requête.
    """

    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    """Contrat de sortie compatible OpenAI pour `POST /v1/embeddings`.

    Attributes:
        object: Type de conteneur (`"list"`).
        data: Liste ordonnée des vecteurs générés.
        model: Identifiant du modèle d'embeddings utilisé.
        usage: Compteurs estimatifs de tokens traités.
    """

    object: str = "list"
    data: list[EmbeddingDataItem]
    model: str
    usage: EmbeddingUsage


def _verify_supported_model_dimension(
    model_name: str,
    expected_dimension: int,
) -> None:
    """Vérifie que le modèle demandé est nativement supporté avec la dimension attendue.

    Args:
        model_name: Identifiant Hugging Face / FastEmbed du modèle d'embeddings.
        expected_dimension: Dimension vectorielle contractuelle attendue (384 en V2).

    Returns:
        None.

    Raises:
        RuntimeError: Si le modèle est absent du registre FastEmbed ou si sa dimension diffère.
    """
    supported_models = TextEmbedding.list_supported_models()
    matching = [item for item in supported_models if item.get("model") == model_name]
    if not matching:
        raise RuntimeError(
            f"Le modèle '{model_name}' n'est pas supporté nativement par FastEmbed."
        )

    actual_dim = matching[0].get("dim")
    if actual_dim != expected_dimension:
        raise RuntimeError(
            f"Dimension incohérente pour '{model_name}' : attendu {expected_dimension}, "
            f"obtenu {actual_dim}."
        )


def _load_embedding_model(
    model_name: str,
    expected_dimension: int,
    cache_dir: str,
) -> TextEmbedding:
    """Initialise le modèle `TextEmbedding` local et valide la dimension produite.

    Args:
        model_name: Identifiant du modèle FastEmbed à charger.
        expected_dimension: Dimension attendue des vecteurs produits (384).
        cache_dir: Répertoire de cache persistant pour les poids ONNX.

    Returns:
        L'instance `TextEmbedding` prête à calculer des vecteurs.

    Raises:
        RuntimeError: Si le chargement ou le contrôle de dimension échoue.
    """
    _verify_supported_model_dimension(model_name, expected_dimension)
    os.makedirs(cache_dir, exist_ok=True)

    # Chargement du modèle ONNX dans le répertoire persistant monté en volume Docker
    embedding_model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    # Test de fumée au démarrage garantissant l'alignement strict avec vector(384)
    sample_vectors = list(embedding_model.embed(["nexus platform health check"]))
    if not sample_vectors or len(sample_vectors[0]) != expected_dimension:
        actual_len = len(sample_vectors[0]) if sample_vectors else 0
        raise RuntimeError(
            f"Le test de démarrage du modèle '{model_name}' a produit une dimension "
            f"invalide ({actual_len} au lieu de {expected_dimension})."
        )

    return embedding_model


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Gère le cycle de vie du microservice en préchargeant le modèle FastEmbed.

    Args:
        fastapi_app: Instance `FastAPI` dont l'état applicatif porte le modèle chargé.

    Yields:
        None pendant la durée d'exécution du serveur HTTP.
    """
    fastapi_app.state.model_name = DEFAULT_MODEL_NAME
    fastapi_app.state.embedding_dimension = DEFAULT_EMBEDDING_DIMENSION
    fastapi_app.state.batch_size = DEFAULT_BATCH_SIZE
    fastapi_app.state.embedding_model = _load_embedding_model(
        model_name=DEFAULT_MODEL_NAME,
        expected_dimension=DEFAULT_EMBEDDING_DIMENSION,
        cache_dir=DEFAULT_CACHE_PATH,
    )
    yield
    fastapi_app.state.embedding_model = None


app = FastAPI(
    title="Nexus Local Embeddings Service",
    description=(
        "Service local d'embeddings multilingues (384 dimensions) basé sur FastEmbed "
        "et compatible avec l'API OpenAI / LiteLLM Proxy."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["Monitoring"])
def health_check() -> dict[str, Any]:
    """Vérifie que le modèle d'embeddings local est chargé et opérationnel.

    Args:
        Aucun argument requis.

    Returns:
        Un dictionnaire exposant le statut, le modèle actif et la dimension vectorielle.

    Raises:
        HTTPException: `503 Service Unavailable` si le modèle n'est pas initialisé.
    """
    model = getattr(app.state, "embedding_model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Le modèle d'embeddings local n'est pas encore initialisé.",
        )

    return {
        "status": "ok",
        "service": "nexus-embeddings-service",
        "model": getattr(app.state, "model_name", DEFAULT_MODEL_NAME),
        "dimension": getattr(app.state, "embedding_dimension", DEFAULT_EMBEDDING_DIMENSION),
    }


@app.post(
    "/v1/embeddings",
    response_model=EmbeddingResponse,
    status_code=status.HTTP_200_OK,
    tags=["Embeddings"],
)
def create_embeddings(payload: EmbeddingRequest) -> EmbeddingResponse:
    """Calcule les embeddings vectoriels de dimension 384 pour un ou plusieurs textes.

    La route est synchrone afin que FastAPI l'exécute dans un threadpool dédié sans
    bloquer la boucle événementielle asynchrone ni les sondes `/health`.

    Args:
        payload: Requête compatible OpenAI contenant `input` (texte ou liste de textes).

    Returns:
        Un objet `EmbeddingResponse` contenant les vecteurs normalisés de dimension 384.

    Raises:
        HTTPException: `503` si le modèle n'est pas prêt, ou `500` si la dimension
            produite ne correspond pas au contrat pgvector (`384`).
    """
    model: Optional[TextEmbedding] = getattr(app.state, "embedding_model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modèle d'embeddings indisponible.",
        )

    texts = [payload.input] if isinstance(payload.input, str) else list(payload.input)
    expected_dim: int = getattr(app.state, "embedding_dimension", DEFAULT_EMBEDDING_DIMENSION)
    batch_size: int = getattr(app.state, "batch_size", DEFAULT_BATCH_SIZE)
    active_model_name: str = getattr(app.state, "model_name", DEFAULT_MODEL_NAME)

    # Calcul des vecteurs par lots bornés (<= 32 textes par batch par défaut)
    raw_vectors = list(model.embed(texts, batch_size=batch_size))

    data_items: list[EmbeddingDataItem] = []
    for idx, vector in enumerate(raw_vectors):
        vector_floats = [float(coord) for coord in vector]
        if len(vector_floats) != expected_dim:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=(
                    f"Dimension d'embedding inattendue à l'index {idx} : "
                    f"{len(vector_floats)} != {expected_dim}."
                ),
            )
        data_items.append(
            EmbeddingDataItem(
                index=idx,
                embedding=vector_floats,
            )
        )

    # Estimation simple du nombre de tokens d'entrée pour la compatibilité OpenAI/LiteLLM
    estimated_tokens = sum(max(1, len(text.split())) for text in texts)

    return EmbeddingResponse(
        data=data_items,
        model=payload.model or active_model_name,
        usage=EmbeddingUsage(
            prompt_tokens=estimated_tokens,
            total_tokens=estimated_tokens,
        ),
    )
