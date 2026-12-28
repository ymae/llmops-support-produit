"""Clients partagés des services de la chaîne RAG.

Ce module instancie, à partir settings de config.py :
- meili_client : client Meilisearch pour l'indexation et la recherche des documents et de leurs fragments vectorisés (chunks).
- redis_client : client Redis dont les réponses sont mises en cache pour accélérer les requêtes répétées et réduire la charge sur les services de recherche et d'embedding.
"""

import meilisearch
import redis
from .config import settings

meili_client = meilisearch.Client(settings.MEILI_URL, settings.MEILI_KEY)
redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)
