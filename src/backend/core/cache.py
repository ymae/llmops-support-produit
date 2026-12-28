"""Cache JSON dans Redis pour la chaîne RAG.

Une panne de Redis n'interrompt pas la requête : la lecture renvoie alors
`None` et l'écriture est ignorée.
"""

import hashlib
import json
from typing import Any

from redis import RedisError

from src.backend.core.clients import redis_client
from src.backend.observability.logger import log_structured_event


def md5_hash(text: str) -> str:
    """Retourne l'empreinte MD5 d'un texte, utilisée comme clé de cache."""
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def get_json(key: str) -> Any | None:
    """Lit une valeur JSON du cache, ou `None` si elle est absente ou illisible."""
    try:
        value = redis_client.get(key)
        return json.loads(value) if value else None
    except (RedisError, json.JSONDecodeError) as exc:
        _log_cache_error(exc)
        return None


def set_json(key: str, value: Any, ttl: int) -> None:
    """Écrit une valeur JSON dans le cache pour `ttl` secondes."""
    try:
        redis_client.set(key, json.dumps(value), ex=ttl)
    except RedisError as exc:
        _log_cache_error(exc)


def _log_cache_error(exc: Exception) -> None:
    log_structured_event(
        event="cache_error",
        message="Cache Redis indisponible ou illisible.",
        level="WARNING",
        extra_data={"error": str(exc)},
    )
