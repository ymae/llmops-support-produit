"""Point d'entrée principal du microservice FastAPI (Backend API).

Ce module expose :
- `GET /health` : sonde de disponibilité du conteneur `backend-api` et des services RAGOps.
- `POST /api/v1/auth/login` : authentification opérateur et émission d'un jeton JWT signé (HS256).
- `GET /api/v1/auth/me` : vérification du jeton Bearer / JWT et restitution du profil opérateur.
- `POST /api/v1/chat` : route métier sécurisée par `HTTPBearer`, validée par
  Pydantic (`ChatRequest` / `ChatResponse`), orchestrée par LangChain et tracée
  dans le Logger JSON structuré ainsi que dans Langfuse local.
- `GET /api/v1/history/{session_id}` : consultation de l'historique conversationnel d'une session.
- `DELETE /api/v1/history/{session_id}` : réinitialisation de l'historique d'une session.
- `POST /api/v1/ingest` : ingestion idempotente des CSV métier et des guides Markdown V2.
- `GET /metrics` : exposition des métriques Prometheus (`api_requests_total`, `api_request_duration_seconds`).
"""

import asyncio
import time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import httpx
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
import psycopg
import redis

from src.backend.api.dependencies import get_current_operator, run_llm_safely
from src.backend.core.chains import generate_chat_response
from src.backend.core.config import get_settings
from src.backend.core.ingestion import run_full_ingestion
from src.backend.core.schemas import (
    ChatRequest,
    ChatResponse,
    HistoryResponse,
    IngestResponse,
    LoginRequest,
    OperatorUser,
    TokenResponse,
)
from src.backend.core.security import (
    authenticate_operator_credentials,
    create_access_token,
    verify_bearer_token,
)
from src.backend.memory import session_memory
from src.backend.observability.logger import log_structured_event


# Instanciation de l'application FastAPI
app = FastAPI(
    title="API Backend pour l'assistant Support Produit Nexus",
    description=(
        "API Backend pour l'assistant Support Produit Nexus "
        "destiné aux agents et responsables du support technique."
    ),
    version="2.0.0",
)

# --- Définition des métriques Prometheus ---
registry = CollectorRegistry()

# Counter 'api_requests_total', labellisé par endpoint, méthode HTTP et code statut
api_requests_total = Counter(
    "api_requests_total",
    "Total number of API requests",
    ["endpoint", "method", "status_code"],
    registry=registry,
)

# Histogram 'api_request_duration_seconds', labellisé par endpoint, méthode HTTP et code statut
api_request_duration_seconds = Histogram(
    "api_request_duration_seconds",
    "API request duration in seconds",
    ["endpoint", "method", "status_code"],
    registry=registry,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Intercepte et journalise toutes les erreurs de validation du contrat Pydantic.

    Permet de tracer dans `logs/app.jsonl` les rejets déterministes d'entrée
    (notamment le cas `CLI-099` / `GD-08` ou les payloads incomplets) avant
    tout appel au modèle LLM.

    Args:
        request: Objet `Request` HTTP FastAPI.
        exc: Exception `RequestValidationError` levée par Pydantic/FastAPI.

    Returns:
        Une réponse `JSONResponse` avec le code `HTTP 422 Unprocessable Entity`.
    """
    # Extraction prudente des métadonnées présentes dans le corps de la requête
    body_data: dict[str, Any] = exc.body if isinstance(exc.body, dict) else {}
    raw_session_id = body_data.get("session_id")
    raw_operator_id = body_data.get("operator_id")
    raw_operator_role = body_data.get("operator_role")
    raw_client_id = body_data.get("client_id")
    raw_severity = body_data.get("severity")

    # Sérialisation propre des détails d'erreur Pydantic pour l'audit JSON
    sanitized_errors = [
        {
            "loc": [str(item) for item in err.get("loc", [])],
            "msg": str(err.get("msg", "")),
            "type": str(err.get("type", "")),
        }
        for err in exc.errors()
    ]

    log_structured_event(
        event="validation_error",
        message="Rejet du contrat d'entrée Pydantic sur la requête API.",
        level="WARNING",
        session_id=str(raw_session_id) if raw_session_id else None,
        operator_id=str(raw_operator_id) if raw_operator_id else None,
        operator_role=str(raw_operator_role) if raw_operator_role else None,
        client_id=str(raw_client_id) if raw_client_id else None,
        severity=str(raw_severity) if raw_severity else None,
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        extra_data={
            "path": str(request.url.path),
            "errors": sanitized_errors,
        },
    )

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": sanitized_errors},
    )


def _check_postgres_health(database_url: str) -> str:
    """Vérifie la disponibilité de PostgreSQL via une requête `SELECT 1`.

    Args:
        database_url: Chaîne de connexion PostgreSQL cible.

    Returns:
        `"ok"` si la connexion et la requête réussissent, sinon un code d'erreur sans secret.
    """
    try:
        with psycopg.connect(database_url, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        return "ok"
    except Exception as exc:
        return f"error:{type(exc).__name__}"


def _check_redis_health(redis_url: str) -> str:
    """Vérifie la disponibilité du cache Redis via la commande `PING`.

    Args:
        redis_url: URL de connexion Redis cible.

    Returns:
        `"ok"` si Redis répond au ping, sinon un code d'erreur sans secret.
    """
    client: redis.Redis | None = None
    try:
        client = redis.Redis.from_url(
            redis_url,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        if client.ping():
            return "ok"
        return "error:PingFailed"
    except Exception as exc:
        return f"error:{type(exc).__name__}"
    finally:
        if client is not None:
            client.close()


async def _check_meilisearch_health(meili_url: str, meili_key: str) -> str:
    """Vérifie la disponibilité du moteur Meilisearch via son endpoint `/health`.

    Args:
        meili_url: URL racine du serveur Meilisearch.
        meili_key: Clé maîtresse Meilisearch optionnelle transmise en Bearer.

    Returns:
        `"ok"` si `/health` répond avec un statut valide, sinon un code d'erreur sans secret.
    """
    health_url = f"{meili_url.rstrip('/')}/health"
    headers = {"Authorization": f"Bearer {meili_key}"} if meili_key else {}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(health_url, headers=headers)
            if response.status_code != status.HTTP_200_OK:
                return f"error:HTTP{response.status_code}"
            payload = response.json()
            if payload.get("status") in {"available", "ok"}:
                return "ok"
            return "error:InvalidMeiliState"
    except Exception as exc:
        return f"error:{type(exc).__name__}"


@app.get("/health", tags=["Monitoring"])
async def health_check() -> dict[str, Any]:
    """Vérifie l'état de santé du microservice Backend API et des services RAGOps V2.

    Lorsque `RAG_ENABLED` est actif, sonde en parallèle PostgreSQL (`SELECT 1`),
    Meilisearch (`/health`) et Redis (`PING`) sans exposer de secrets.

    Args:
        Aucun argument requis.

    Returns:
        Un dictionnaire indiquant le statut global (`ok` ou `degraded`), la version
        et l'état détaillé de chaque dépendance RAGOps.
    """
    settings = get_settings()
    if not settings.rag_enabled:
        return {
            "status": "ok",
            "service": "nexus-support-backend-api",
            "version": "2.0.0-rag",
            "rag_enabled": False,
            "checks": {
                "postgres": "disabled",
                "meilisearch": "disabled",
                "redis": "disabled",
            },
        }

    # Exécution parallèle des sondes réseau vers PostgreSQL, Meilisearch et Redis
    pg_status, meili_status, redis_status = await asyncio.gather(
        asyncio.to_thread(_check_postgres_health, settings.POSTGRES_URI),
        _check_meilisearch_health(settings.MEILI_URL, settings.MEILI_KEY),
        asyncio.to_thread(_check_redis_health, settings.REDIS_URL),
    )

    checks = {
        "postgres": pg_status,
        "meilisearch": meili_status,
        "redis": redis_status,
    }
    overall_status = (
        "ok" if all(value == "ok" for value in checks.values()) else "degraded"
    )

    return {
        "status": overall_status,
        "service": "nexus-support-backend-api",
        "version": "2.0.0-rag",
        "rag_enabled": True,
        "checks": checks,
    }


@app.post(
    "/api/v1/auth/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    tags=["Authentification"],
)
async def login_endpoint(credentials: LoginRequest) -> TokenResponse:
    """Authentifie un opérateur support (`agent` ou `manager`) et délivre un jeton JWT signé (HS256).

    Args:
        credentials: Couple identifiant/mot de passe soumis par l'opérateur.

    Returns:
        Un objet `TokenResponse` contenant le jeton JWT signé et le rôle de l'opérateur.

    Raises:
        HTTPException: `401 Unauthorized` si les identifiants sont incorrects.
    """
    operator_user = authenticate_operator_credentials(
        credentials.username,
        credentials.password,
    )
    if operator_user is None:
        log_structured_event(
            event="auth_login_failed",
            message="Échec d'authentification opérateur sur /api/v1/auth/login.",
            level="WARNING",
            operator_id=credentials.username,
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identifiant ou mot de passe opérateur incorrect.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(
        operator_id=operator_user.username,
        operator_role=operator_user.role,
    )
    log_structured_event(
        event="auth_login_success",
        message="Authentification opérateur réussie et émission du jeton JWT HS256.",
        level="INFO",
        operator_id=operator_user.username,
        operator_role=operator_user.role.value,
        status_code=status.HTTP_200_OK,
    )
    return TokenResponse(
        access_token=access_token,
        operator_id=operator_user.username,
        operator_role=operator_user.role,
    )


@app.get(
    "/api/v1/auth/me",
    response_model=OperatorUser,
    status_code=status.HTTP_200_OK,
    tags=["Authentification"],
)
async def me_endpoint(
    current_operator: OperatorUser = Depends(get_current_operator),
) -> OperatorUser:
    """Retourne le profil de l'opérateur authentifié par son jeton Bearer / JWT.

    Args:
        current_operator: Profil extrait du jeton validé par `get_current_operator`.

    Returns:
        L'objet `OperatorUser` contenant `username` et `role`.
    """
    return current_operator


@app.post(
    "/api/v1/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    tags=["Support Copilot"],
)
async def chat_endpoint(
    payload: ChatRequest,
    _token: str = Depends(verify_bearer_token),
) -> ChatResponse:
    """Traite une requête conversationnelle d'un agent ou responsable support.

    Cette route :
    1. Vérifie le jeton Bearer / JWT via la dépendance `verify_bearer_token`.
    2. Valide strictement le payload d'entrée via le schéma `ChatRequest`.
    3. Journalise la réception du ticket dans `logs/app.jsonl`.
    4. Appelle `generate_chat_response` via `run_llm_safely` (RAGOps V2 / LangChain -> LiteLLM Proxy + Langfuse local).
    5. Met à jour les métriques Prometheus (`api_requests_total`, `api_request_duration_seconds`).
    6. Journalise le succès technique (`HTTP 200`) et retourne `ChatResponse`.

    Args:
        payload: Requête support validée par Pydantic (`ChatRequest`).
        _token: Jeton d'authentification Bearer ou JWT validé par `verify_bearer_token`.

    Returns:
        Un objet `ChatResponse` contenant la réponse, le contexte client,
        les indicateurs de gouvernance humaine et le `trace_id`.

    Raises:
        HTTPException: `413`/`429` en cas de limite fournisseur ou `502 Bad Gateway`
            si la passerelle LiteLLM Proxy est injoignable.
    """
    # Journalisation de la requête entrante validée
    log_structured_event(
        event="chat_request_received",
        message="Réception d'une requête support valide sur /api/v1/chat.",
        level="INFO",
        session_id=payload.session_id,
        operator_id=payload.operator_id,
        operator_role=payload.operator_role.value,
        client_id=payload.client_id,
        severity=payload.severity.value,
        status_code=status.HTTP_200_OK,
        extra_data={"history_length": len(payload.history)},
    )

    # Orchestration LangChain, LiteLLM & Langfuse avec mesure Prometheus
    start = time.perf_counter()
    try:
        response = await run_llm_safely(
            action=lambda: generate_chat_response(payload),
            payload=payload,
        )
    except HTTPException as exc:
        # Métrique Prometheus : comptage et latence lors d'une erreur HTTP d'inférence
        api_requests_total.labels(
            endpoint="/api/v1/chat",
            method="POST",
            status_code=str(exc.status_code),
        ).inc()

        api_request_duration_seconds.labels(
            endpoint="/api/v1/chat",
            method="POST",
            status_code=str(exc.status_code),
        ).observe(time.perf_counter() - start)
        raise

    # Clôture de la trace système dans le Logger JSON
    log_structured_event(
        event="chat_response_success",
        message="Réponse générée et validée avec succès pour l'agent support.",
        level="INFO",
        session_id=payload.session_id,
        operator_id=payload.operator_id,
        operator_role=payload.operator_role.value,
        client_id=payload.client_id,
        severity=payload.severity.value,
        trace_id=response.trace_id,
        status_code=status.HTTP_200_OK,
        extra_data={
            "requires_human_validation": response.requires_human_validation,
            "escalation_required": response.escalation_required,
            "sources_count": len(response.sources),
        },
    )

    # Métrique Prometheus : comptage et latence des requêtes nominales (HTTP 200)
    api_requests_total.labels(
        endpoint="/api/v1/chat",
        method="POST",
        status_code="200",
    ).inc()

    api_request_duration_seconds.labels(
        endpoint="/api/v1/chat",
        method="POST",
        status_code="200",
    ).observe(time.perf_counter() - start)

    return response


@app.get(
    "/api/v1/history/{session_id}",
    response_model=HistoryResponse,
    status_code=status.HTTP_200_OK,
    tags=["Assistant Support"],
)
async def get_session_history_endpoint(
    session_id: str,
    _token: str = Depends(verify_bearer_token),
) -> HistoryResponse:
    """Retourne l'historique complet des échanges enregistrés pour une session support.

    Args:
        session_id: Identifiant unique de la session conversationnelle.
        _token: Jeton Bearer / JWT validé.

    Returns:
        Un objet `HistoryResponse` contenant les entrées de la session.
    """
    entries = session_memory.get_history(session_id)
    return HistoryResponse(session_id=session_id, history=entries)


@app.delete(
    "/api/v1/history/{session_id}",
    status_code=status.HTTP_200_OK,
    tags=["Assistant Support"],
)
async def clear_session_history_endpoint(
    session_id: str,
    _token: str = Depends(verify_bearer_token),
) -> dict[str, str]:
    """Efface l'historique en mémoire d'une session support donnée.

    Args:
        session_id: Identifiant unique de la session conversationnelle à purger.
        _token: Jeton Bearer / JWT validé.

    Returns:
        Un dictionnaire confirmant la suppression de l'historique de la session.
    """
    session_memory.clear_history(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.post(
    "/api/v1/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    tags=["RAGOps Ingestion"],
)
async def ingest_corpus_endpoint(
    current_operator: OperatorUser = Depends(get_current_operator),
) -> IngestResponse:
    """Exécute le pipeline idempotent d'ingestion CSV et Markdown dans PostgreSQL et Meilisearch.

    Protégé par `HTTPBearer` (JWT HS256 ou `API_SECRET_TOKEN`) via `get_current_operator`.

    Args:
        current_operator: Opérateur authentifié déclenchant l'ingestion.

    Returns:
        Un objet `IngestResponse` résumant les volumes traités et l'indexation.

    Raises:
        HTTPException: `404` si un fichier source manque, ou `502` si une erreur
            infrastructurelle (PostgreSQL, Meilisearch ou TEI) survient.
    """
    settings = get_settings()
    try:
        return await run_full_ingestion(settings)
    except FileNotFoundError as exc:
        log_structured_event(
            event="rag_ingest_error",
            message=f"Fichier source manquant lors de l'ingestion : {exc}",
            level="ERROR",
            operator_id=current_operator.username,
            operator_role=current_operator.role.value,
            status_code=status.HTTP_404_NOT_FOUND,
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        log_structured_event(
            event="rag_ingest_error",
            message=f"Échec du pipeline d'ingestion RAGOps : {exc}",
            level="ERROR",
            operator_id=current_operator.username,
            operator_role=current_operator.role.value,
            status_code=status.HTTP_502_BAD_GATEWAY,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Échec du pipeline d'ingestion RAGOps : {exc}",
        ) from exc


# Exposition des métriques Prometheus pour le scraping par le serveur Prometheus
@app.get("/metrics", tags=["Monitoring"])
async def metrics(request: Request) -> Response:
    """Expose les métriques Prometheus collectées par le microservice Backend API.

    Args:
        request: Objet `Request` HTTP FastAPI.

    Returns:
        Une réponse HTTP `text/plain` sérialisant le registre Prometheus courant.
    """
    _ = request
    return Response(content=generate_latest(registry), media_type="text/plain")
