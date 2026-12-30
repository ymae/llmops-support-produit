"""Module de configuration centralisée du microservice Backend API.

Ce module utilise `pydantic-settings` pour charger et valider les variables
d'environnement depuis le fichier `.env` ou l'environnement système Docker.
Il couvre également les paramètres de la chaîne RAG (Meilisearch, Redis,
embeddings et base de métadonnées PostgreSQL).
Il garantit notamment que l'observabilité cognitive Langfuse pointe par défaut
vers l'instance locale auto-hébergée (`http://localhost:3000`) et jamais vers
le cloud public.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Classe de configuration principale.

    Centralise les paramètres de connexion à LiteLLM Proxy, les secrets de
    sécurité API (Bearer Token et JWT HS256), la configuration du système
    d'observabilité (Logger JSON + Langfuse), ainsi que les services de la
    chaîne RAG (Meilisearch, Redis, embeddings et PostgreSQL).
    Chaque champ est surchargeable par la variable d'environnement de même nom.
    """

    # Configuration du chargement depuis le fichier .env à la racine du projet
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- 1. Fournisseur LLM Externe (Groq via LiteLLM Proxy) ---
    groq_api_key: str = Field(
        default="gsk_placeholder_key",
        description="Clé API externe Groq (utilisée par le conteneur litellm-proxy).",
    )
    groq_model_name: str = Field(
        default="groq/openai/gpt-oss-20b",
        description="Identifiant du modèle Groq cible routé par LiteLLM Proxy.",
    )
    litellm_master_key: str = Field(
        default="sk-nexus-litellm-master-key-v1",
        description="Clé maîtresse d'authentification auprès du conteneur LiteLLM Proxy.",
    )
    litellm_proxy_url: str = Field(
        default="http://litellm-proxy:4000/v1",
        description="URL interne du serveur LiteLLM Proxy compatible OpenAI.",
    )
    litellm_model_name: str = Field(
        default="nexus-support-llm",
        description="Alias du modèle déclaré dans la configuration LiteLLM Proxy.",
    )
    llm_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Température d'inférence faible pour privilégier la rigueur factuelle.",
    )
    llm_request_timeout: float = Field(
        default=30.0,
        gt=0.0,
        description="Délai maximal d'attente (en secondes) lors d'un appel à LiteLLM Proxy.",
    )

    # --- 2. Sécurité API Backend (FastAPI HTTPBearer & JWT HS256) ---
    api_secret_token: str = Field(
        default="nexus-v1-secret-bearer-token-2026",
        description="Jeton secret Bearer statique autorisé pour accéder aux routes métiers FastAPI.",
    )
    jwt_secret_key: str = Field(
        default="nexus-v1-jwt-hs256-secret-key-2026-change-me",
        description="Clé secrète de signature des jetons JWT inter-services (HS256).",
    )
    jwt_algorithm: str = Field(
        default="HS256",
        description="Algorithme cryptographique utilisé pour signer les jetons JWT.",
    )
    jwt_expire_minutes: int = Field(
        default=60,
        gt=0,
        description="Durée de validité (en minutes) d'un jeton JWT opérateur.",
    )
    backend_api_url: str = Field(
        default="http://backend-api:8080",
        description="URL du microservice backend appelée par le frontend Streamlit.",
    )

    # --- 3. Authentification Opérateurs Frontend (Streamlit) ---
    agent_username: str = Field(
        default="agent",
        description="Identifiant de connexion du profil Agent Support (rôle AGENT).",
    )
    agent_password: str = Field(
        default="agent-pass",
        description="Mot de passe du profil Agent Support.",
    )
    manager_username: str = Field(
        default="manager",
        description="Identifiant de connexion du profil Responsable Support (rôle MANAGER).",
    )
    manager_password: str = Field(
        default="manager-pass",
        description="Mot de passe du profil Responsable Support.",
    )

    # --- 4. Observabilité Niveau 1 : Logger JSON Structuré Local ---
    log_level: str = Field(
        default="INFO",
        description="Niveau de sévérité minimal pour la journalisation système.",
    )
    log_file_path: str = Field(
        default="logs/app.jsonl",
        description="Chemin relatif ou absolu du fichier local de traces JSONL.",
    )

    # --- 5. Observabilité Niveau 2 : Langfuse Auto-Hébergé Local ---
    langfuse_enabled: bool = Field(
        default=True,
        description="Active ou désactive l'envoi des traces cognitives vers Langfuse local.",
    )
    langfuse_public_key: str = Field(
        default="pk-lf-local-nexus",
        description="Clé publique locale du projet Langfuse auto-hébergé.",
    )
    langfuse_secret_key: str = Field(
        default="sk-lf-local-nexus",
        description="Clé secrète locale du projet Langfuse auto-hébergé.",
    )
    langfuse_host: str = Field(
        default="http://localhost:3000",
        description="Hôte de l'instance Langfuse locale (surchargé par http://langfuse-server:3000 dans Docker).",
    )

    # --- 6. Application ---
    APP_NAME: str = Field(
        default="Nexus Support RAG API",
        description="Nom applicatif de l'API.",
    )
    APP_VERSION: str = Field(
        default="2.0.0",
        description="Version applicative de l'API.",
    )

    # --- 7. RAG : moteur de recherche Meilisearch et cache Redis ---
    MEILI_URL: str = Field(
        default="http://meilisearch:7700",
        description="URL interne du serveur Meilisearch.",
    )
    MEILI_KEY: str = Field(
        default="macle-meilisearch",
        description="Clé maîtresse Meilisearch (surchargeable dans `.env`).",
    )
    MEILI_INDEX: str = Field(
        default="documents",
        description="Index des documents complets.",
    )
    CHUNKS_INDEX: str = Field(
        default="chunks",
        description="Index des fragments vectorisés.",
    )
    REDIS_URL: str = Field(
        default="redis://redis:6379/0",
        description="URL de connexion à Redis.",
    )

    # --- 8. RAG : embeddings (TEI) et évaluation RAGAS ---
    EMBED_DIM: int = Field(
        default=384,
        description="Dimension des vecteurs, alignée sur le modèle d'embedding.",
    )
    EMBEDDING_MODEL_NAME: str = Field(
        default="local-embeddings",
        description="Alias du modèle d'embedding à déclarer dans LiteLLM Proxy.",
    )
    TEI_EMBEDDINGS_URL: str = Field(
        default="http://tei-embeddings:80/v1",
        description="Accès direct au serveur d'embeddings TEI.",
    )

    # --- 9. RAG : base de métadonnées PostgreSQL & paramètres workflow V2 ---
    POSTGRES_URI: str = Field(
        default="postgresql://ragops:pass_defaut_postgres@postgres:5432/metadata",
        description="URI de la base de métadonnées.",
    )
    rag_enabled: bool = Field(
        default=True,
        description="Active le workflow RAG V2 (PostgreSQL + Meilisearch) ; false conserve le mode V1 Baseline.",
    )
    data_dir: str = Field(
        default="donnees",
        description="Répertoire racine contenant les données tabulaires CSV et les guides Markdown.",
    )
    rag_top_k: int = Field(
        default=5,
        gt=0,
        description="Nombre final de chunks documentaires retenus après reranking cosinus.",
    )
    rag_candidates_limit: int = Field(
        default=20,
        gt=0,
        description="Nombre maximal de candidats remontés par Meilisearch avant reranking.",
    )
    rag_max_chunks_per_doc: int = Field(
        default=2,
        gt=0,
        description="Nombre maximal de fragments retenus par document source lors du reranking.",
    )
    rag_min_similarity_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Seuil minimal de similarité cosinus en dessous duquel aucune source n'est jugée fiable.",
    )
    rag_semantic_ratio: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Poids de la composante sémantique dans la recherche hybride Meilisearch.",
    )

    seuil_accuracy: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="% minimale de tickets réussis pour autoriser la promotion.",
    )
    seuil_mots_cles: float = Field(
        default=0.66,
        ge=0.0,
        le=1.0,
        description="% minimale de mots-clés attendus pour qu'un ticket soit réussi.",
    )

    def get_resolved_log_path(self) -> Path:
        """Résout le chemin du fichier de log JSON et garantit l'existence du dossier parent.

        Args:
            Aucun argument requis.

        Returns:
            Un objet `Path` pointant vers le fichier de journalisation JSONL.

        Raises:
            OSError: Si la création du répertoire parent échoue pour des raisons de permissions.
        """
        # Conversion de la chaîne de configuration en chemin système Path
        log_path = Path(self.log_file_path)
        # Création automatique de l'arborescence parente (ex: logs/) si elle n'existe pas
        log_path.parent.mkdir(parents=True, exist_ok=True)
        return log_path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retourne une instance singleton mise en cache de la configuration `Settings`.

    Permet d'éviter la relecture disque répétée du fichier `.env` à chaque requête
    HTTP tout en facilitant la surcharge lors des tests unitaires `pytest`.

    Args:
        Aucun argument requis.

    Returns:
        L'instance unique de `Settings` initialisée avec les variables courantes.
    """
    # Instanciation unique mise en cache mémoire
    return Settings()

settings = get_settings()