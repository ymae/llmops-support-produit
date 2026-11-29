from typing import Dict, Any
from fastapi import HTTPException
from src.backend.core.clients import meili_client
from src.backend.core.config import settings
from src.backend.core.embeddings import generate_embeddings
from src.backend.observability.logger import log_structured_event


async def search_documents(query: str, k: int) -> Dict[str, Any]:
    """Recherche textuelle dans l'index des documents."""
    if not query.strip():
        raise HTTPException(422, "Requête ne peut pas être vide")
    index = meili_client.get_index(settings.MEILI_INDEX)
    res = index.search(query, {"limit": k, "attributesToRetrieve": ["*"], "attributesToHighlight": ["text", "content"]})
    return {"hits": res["hits"], "total": res["estimatedTotalHits"], "index_used": "documents", "search_method": "text"}


async def search_chunks(query: str, k: int, use_embeddings: bool = True) -> Dict[str, Any]:
    """Recherche dans les fragments, en mode hybride (vecteur + texte) facultatif."""
    if not query.strip():
        raise HTTPException(422, "Requête ne peut pas être vide")

    try:
        chunks_index = meili_client.get_index(settings.CHUNKS_INDEX)
        search_method = "text"

        if use_embeddings:
            try:
                emb = await generate_embeddings([query], input_type="query")
                if emb:
                    query_vec = emb[0]

                    res = chunks_index.search(query, {
                        "vector": query_vec,
                        "hybrid": {"semanticRatio": 0.8, "embedder": "default"},
                        "limit": k,
                        "attributesToRetrieve": ["*"]
                    })
                    search_method = "hybrid"
                    return {"hits": res["hits"], "total": res["estimatedTotalHits"], "index_used": "chunks", "search_method": search_method}
            except Exception as e:
                log_structured_event(
                    event="rag_vector_search_failed",
                    message="Échec de la recherche vectorielle, repli sur la recherche textuelle.",
                    level="WARNING",
                    extra_data={"error": str(e)},
                )

        res = chunks_index.search(query, {"limit": k, "attributesToRetrieve": ["*"], "attributesToHighlight": ["text", "content"]})
        return {"hits": res["hits"], "total": res["estimatedTotalHits"], "index_used": "chunks", "search_method": "text"}
    except Exception as e:
        log_structured_event(
            event="rag_search_failed",
            message="Recherche documentaire indisponible, aucun fragment renvoyé.",
            level="WARNING",
            extra_data={"error": str(e)},
        )
        return {"hits": [], "total": 0, "index_used": "chunks", "search_method": "none"}
