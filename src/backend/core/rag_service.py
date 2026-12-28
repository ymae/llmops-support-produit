from typing import Dict, Any, List
from src.backend.core.cache import get_json, md5_hash, set_json
from src.backend.core.clients import meili_client
from src.backend.core.config import settings
from src.backend.core.embeddings import generate_embeddings
from src.backend.core.llm_service import generate_rag_answer
from src.backend.observability.logger import log_structured_event


def _select_chunks(hits: List[dict], k: int) -> List[dict]:
    # Limite à 2 fragments par document pour garder un contexte compact
    selected, per_doc = [], {}
    for h in hits:
        doc_id = h.get("document_id", "unknown")
        per_doc[doc_id] = per_doc.get(doc_id, 0)
        if per_doc[doc_id] < 2:
            selected.append(h)
            per_doc[doc_id] += 1
        if len(selected) >= k:
            break
    return selected

async def rag_search(query: str, k: int, use_embeddings: bool = True) -> Dict[str, Any]:
    """Récupère les fragments (recherche hybride si disponible) et synthétise une réponse via le LLM. Mise en cache 10 min."""
    cache_key = f"rag:{md5_hash(f'{query}:{k}:{use_embeddings}')}"
    cached = get_json(cache_key)
    if cached:
        cached["cached"] = True
        return cached

    chunks_index = meili_client.get_index(settings.CHUNKS_INDEX)
    search_method = "text"

    # Tente une recherche hybride avec le vecteur de la requête
    if use_embeddings:
        try:
            q_emb = await generate_embeddings([query], input_type="query")
            if q_emb:
                qv = q_emb[0]
                res = chunks_index.search(
                    query,
                    {
                        "vector": qv,
                        "hybrid": {"semanticRatio": 0.8, "embedder": "default"},
                        "limit": k * 2,
                        "attributesToRetrieve": ["*"]
                    }
                )
                search_method = "hybrid"
            else:
                res = chunks_index.search(query, {"limit": k * 2, "attributesToRetrieve": ["*"]})
        except Exception as e:
            log_structured_event(
                event="rag_hybrid_search_failed",
                message="Échec de la recherche hybride, repli sur la recherche textuelle.",
                level="WARNING",
                extra_data={"error": str(e)},
            )
            res = chunks_index.search(query, {"limit": k * 2, "attributesToRetrieve": ["*"]})
    else:
        res = chunks_index.search(query, {"limit": k * 2, "attributesToRetrieve": ["*"]})

    hits = res.get("hits", [])
    if not hits:
        result = {
            "answer": "Je suis désolé, je n'ai pas pu trouver de fragments pertinents pour répondre à votre question.",
            "chunks": [],
            "total_chunks_found": 0,
            "cached": False,
            "search_method": search_method
        }
        return result  # non mis en cache : l'index peut être rempli quelques secondes plus tard

    selected = _select_chunks(hits, k)

    # Construit le contexte du LLM et la liste des fragments retournés
    context_parts, chunks, contexts = [], [], []
    for i, h in enumerate(selected):
        content = h.get("content") or h.get("text", "")
        title = h.get("title", h.get("metadata", {}).get("title", f"Chunk {i+1}"))
        doc_id = h.get("document_id", f"doc-{i}")
        idx = h.get("chunk_index", i)
        if not content:
            continue
        context_parts.append(f"Document: {title} (Chunk {idx})\nContent: {content}\n")
        contexts.append(content)  # texte intégral, utilisé par l'évaluation RAGAS
        chunks.append({
            "id": h.get("id", f"chunk-{i}"),
            "document_id": doc_id,
            "chunk_index": idx,
            "content": content[:300] + "..." if len(content) > 300 else content,
            "metadata": {k: v for k, v in h.items() if k not in ["text", "content", "_vectors"]}
        })

    if not chunks:
        result = {
            "answer": "Je suis désolé, je n'ai pas pu trouver de fragments pertinents pour répondre à votre question.",
            "chunks": [],
            "total_chunks_found": len(hits),
            "cached": False,
            "search_method": search_method
        }
        return result

    context = "\n".join(context_parts)
    answer = await generate_rag_answer(query, context, search_method)
    answered = not answer.startswith("I found")  # messages de repli de generate_rag_answer

    result = {
        "answer": answer,
        "chunks": chunks,
        "contexts": contexts,
        "total_chunks_found": len(hits),
        "cached": False,
        "search_method": search_method
    }
    if answered:  # ne jamais mettre en cache un échec du LLM
        set_json(cache_key, {**result, "cached": False}, 600)
    return result
