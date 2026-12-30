"""Tests de fiabilité : on fait rencontrer une panne au système, volontairement.
cf jardin-classify p3 monkeypatch

Chaque test est rejouable à l'identique : la panne est SIMULÉE
(monkeypatch), pas subie. « Le système gère les erreurs » n'est pas
une preuve ; un test qui simule le timeout et vérifie la réponse en
est une.

L'isolation (configuration, logs, caches, RAG désactivé) est assurée par
la fixture `autouse` de `conftest.py`.
"""

from collections.abc import Callable
from typing import Any

import httpx
import pytest
from langchain_core.messages import BaseMessage, HumanMessage

from src.backend.api import main as api_module
from src.backend.core import chains as chains_module
from src.backend.core.config import Settings, get_settings
from src.backend.core.llm import LLMTimeoutError, ainvoke_llm


def chat_payload(message: str = "Le service plante au démarrage.") -> dict[str, Any]:
    """Renvoie un payload pour `POST /api/v1/chat`."""
    return {
        "session_id": "sess-fiabilite",
        "operator_id": "agent",
        "operator_role": "AGENT",
        "client_id": "CLI-003",
        "severity": "MEDIUM",
        "message": message,
    }


async def test_timeout_du_llm_renvoie_502(
    async_client: httpx.AsyncClient,
    valid_auth_headers: dict[str, str],
    read_json_logs: Callable[[], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Si le provider ne répond pas : erreur contrôlée, jamais un crash."""

    async def invoke_qui_timeout(
        messages: list[BaseMessage], callbacks: list[Any], settings: Settings
    ) -> str:
        raise LLMTimeoutError("Timeout simulé pour le test")

    # La panne est injectée à l'appel du LLM
    monkeypatch.setattr(chains_module, "invoke_litellm_chat", invoke_qui_timeout)

    response = await async_client.post(
        "/api/v1/chat", json=chat_payload(), headers=valid_auth_headers
    )

    assert response.status_code == 502
    assert "LLM" in response.json()["detail"]
    erreurs = [log for log in read_json_logs() if log["event"] == "llm_inference_error"]
    assert len(erreurs) == 1
    assert erreurs[0]["session_id"] == "sess-fiabilite"  # le diagnostic reste possible


async def test_le_retry_est_borne(monkeypatch: pytest.MonkeyPatch) -> None:
    """1 essai + 1 retry (`max_retries=1`), puis `LLMTimeoutError`"""
    appels: list[str] = []

    async def send_qui_timeout(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        appels.append(str(request.url))
        raise httpx.ReadTimeout("simulé pour le test", request=request)

    # La panne est injectée à l'appel http
    monkeypatch.setattr(httpx.AsyncClient, "send", send_qui_timeout)

    with pytest.raises(LLMTimeoutError):
        await ainvoke_llm([HumanMessage(content="un prompt")])

    assert len(appels) == 2  # 1 essai initial + 1 retry


@pytest.mark.parametrize(
    "payload",
    [{"texte": "champ inconnu"}, chat_payload(message=""), chat_payload(message="   ")],
    ids=["champ_message_absent", "message_vide", "message_blanc"],
)
async def test_entree_invalide_renvoie_422(
    async_client: httpx.AsyncClient,
    valid_auth_headers: dict[str, str],
    payload: dict[str, Any],
) -> None:
    """Le contrat Pydantic rejette l'entrée avant tout appel au LLM."""
    response = await async_client.post(
        "/api/v1/chat", json=payload, headers=valid_auth_headers
    )
    assert response.status_code == 422


async def test_health_signale_une_dependance_en_panne(
    async_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Meilisearch tombé : `/health` répond toujours, avec le statut `degraded`."""

    async def meili_en_panne(url: str, key: str) -> str:
        return "error:ConnectError"

    monkeypatch.setenv("RAG_ENABLED", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(api_module, "_check_postgres_health", lambda url: "ok")
    monkeypatch.setattr(api_module, "_check_redis_health", lambda url: "ok")
    monkeypatch.setattr(api_module, "_check_meilisearch_health", meili_en_panne)

    response = await async_client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["checks"]["meilisearch"] == "error:ConnectError"


async def test_metrics_compte_les_pannes_et_leur_latence(
    async_client: httpx.AsyncClient,
    valid_auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Un échec du LLM doit être visible dans les métriques Prometheus."""

    async def invoke_qui_timeout(
        messages: list[BaseMessage], callbacks: list[Any], settings: Settings
    ) -> str:
        raise LLMTimeoutError("Timeout simulé pour le test")

    monkeypatch.setattr(chains_module, "invoke_litellm_chat", invoke_qui_timeout)

    labels = {"endpoint": "/api/v1/chat", "method": "POST", "status_code": "502"}

    def lire(nom: str) -> float:
        return api_module.registry.get_sample_value(nom, labels) or 0

    requetes_avant = lire("api_requests_total")
    durees_avant = lire("api_request_duration_seconds_count")

    await async_client.post(
        "/api/v1/chat", json=chat_payload(), headers=valid_auth_headers
    )

    # La panne est comptée, avec sa durée
    assert lire("api_requests_total") == requetes_avant + 1
    assert lire("api_request_duration_seconds_count") == durees_avant + 1

    # Et Prometheus pourra la lire sur /metrics
    response = await async_client.get("/metrics")
    ligne = 'endpoint="/api/v1/chat",method="POST",status_code="502"'
    assert f"api_requests_total{{{ligne}}}" in response.text
    assert f"api_request_duration_seconds_count{{{ligne}}}" in response.text
