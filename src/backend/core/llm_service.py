from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.backend.core.llm import get_llm
from src.backend.core.schemas import ChatMessage
from src.backend.observability.logger import log_structured_event


async def generate_chat_completion(messages: List[ChatMessage], model: Optional[str] = None, temperature: float = 0.3) -> str:
    """Appelle l'API de complétion de chat de LiteLLM."""
    options = {"temperature": temperature, "max_tokens": 2000}
    if model:
        options["model"] = model
    response = await get_llm().bind(**options).ainvoke([(m.role, m.content) for m in messages])
    return str(response.content)


async def generate_rag_answer(query: str, context: str, search_method: str) -> str:
    """Interroge LiteLLM avec le contexte issu des fragments récupérés."""
    messages = [
        SystemMessage(content=f"You are a helpful assistant. Answer based on document chunks. Retrieval used {search_method}."),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
    ]
    try:
        response = await get_llm().bind(max_tokens=500).ainvoke(messages)
        return str(response.content)
    except Exception as e:
        log_structured_event(
            event="rag_llm_error",
            message="Échec de la génération de la réponse RAG.",
            level="ERROR",
            extra_data={"error": str(e)},
        )
        return "I found chunks but could not generate an answer due to an error."
