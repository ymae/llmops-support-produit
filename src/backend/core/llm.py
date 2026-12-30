"""Initialisation et mise en cache du client LLM branché sur LiteLLM Proxy.

Ce module utilise `@lru_cache(maxsize=1)` pour créer le modèle de chat au premier appel puis
partager la même instance entre toutes les chaînes LangChain, tout en respectant
strictement la règle de découplage (passage obligatoire par le
conteneur `litellm-proxy`, sans jamais interroger l'API Groq en direct).
"""

from functools import lru_cache

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
import openai

from src.backend.core.config import get_settings


class LLMTimeoutError(Exception):
    """Le fournisseur LLM n'a pas répondu dans le délai."""


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """Retourne l'instance singleton du client `ChatOpenAI` pointant sur LiteLLM Proxy.

    Le modèle est instancié uniquement lors du premier appel puis mis en cache,
    ce qui permet d'importer toute l'application sans connexion réseau et d'éviter
    la recréation coûteuse du pool HTTP à chaque requête support.

    Args:
        Aucun argument requis.

    Returns:
        L'instance `ChatOpenAI` configurée avec `LITELLM_PROXY_URL` et `LITELLM_MASTER_KEY`.
    """
    settings = get_settings()
    return ChatOpenAI(
        model=settings.litellm_model_name,
        api_key=settings.litellm_master_key,
        base_url=settings.litellm_proxy_url,
        temperature=settings.llm_temperature,
        timeout=settings.llm_request_timeout,
        max_retries=1,
    )


async def ainvoke_llm(
    messages: list[BaseMessage], config: RunnableConfig | None = None
) -> BaseMessage:
    """Appelle le modèle et traduit le timeout du SDK en `LLMTimeoutError`.
    L'objectif de cette fonction est d'éviter au code appelant de dépendre des exceptions de `openai`.
    Tous les appels réseau vers le LLM passent par cette fonction ainvoke_llm() au lieu de get_llm().ainvoke() directement.
    Raises:
        LLMTimeoutError: Si LiteLLM Proxy ne répond pas dans le délai.
    """
    try:
        return await get_llm().ainvoke(messages, config=config)
    except openai.APITimeoutError as exc:
        raise LLMTimeoutError(str(exc)) from exc
