import asyncio
import hashlib
import re
from pathlib import Path

from datetime import datetime
from typing import List, Dict, Any
from src.backend.core.chunking import chunk_markdown
from src.backend.core.clients import meili_client
from src.backend.core.config import settings
from src.backend.core.embeddings import generate_embeddings
from src.backend.core.schemas import Document
from src.backend.observability.logger import log_structured_event


async def ingest_documents(documents: List[Document]) -> Dict[str, Any]:
    """Ingest documents into Meilisearch with chunking + embeddings."""

    doc_index = meili_client.get_index(settings.MEILI_INDEX)
    chunks_index = meili_client.get_index(settings.CHUNKS_INDEX)

    processed_docs, processed_chunks, all_chunk_texts = [], [], []

    for doc in documents:
        # Whole document
        proc_doc = {
            "id": doc.id,
            "text": doc.text,
            "content": doc.text,
            "title": doc.metadata.get("title", doc.id),
            "source": doc.metadata.get("source", doc.id),
            "metadata": doc.metadata,
            "indexed_at": datetime.now().isoformat(),
            "chunk_count": 0
        }

        # Chunks
        chunks = chunk_markdown(doc.text)
        proc_doc["chunk_count"] = len(chunks)
        for i, chunk in enumerate(chunks):
            content = chunk["content"]
            chunk_id = f"{doc.id}-chunk-{i}"
            proc_chunk = {
                "id": chunk_id,
                "text": content,
                "content": content,
                "document_id": doc.id,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "title": chunk["title"] or doc.metadata.get("title", doc.id),
                "source": doc.metadata.get("source", doc.id),
                "metadata": doc.metadata,
                "indexed_at": datetime.now().isoformat()
            }
            processed_chunks.append(proc_chunk)
            all_chunk_texts.append(content)

        processed_docs.append(proc_doc)

    # Embeddings
    log_structured_event(
        event="ingestion_embeddings_started",
        message="Génération des embeddings des fragments.",
        extra_data={"chunks_count": len(all_chunk_texts)},
    )
    embeddings = await generate_embeddings(all_chunk_texts)

    if len(embeddings) == len(all_chunk_texts):
        for i, chunk in enumerate(processed_chunks):
            chunk["_vectors"] = {"default": embeddings[i]}
    else:
        log_structured_event(
            event="ingestion_embedding_mismatch",
            message="Nombre de vecteurs incohérent, fragments indexés sans vecteur.",
            level="WARNING",
        )
        for chunk in processed_chunks:
            chunk["_vectors"] = {"default": None}

    # Insert into Meilisearch
    doc_task = doc_index.add_documents(processed_docs)
    chunk_task = chunks_index.add_documents(processed_chunks) if processed_chunks else None

    return {
        "indexed": len(processed_docs),
        "chunks_created": len(processed_chunks),
        "embeddings_generated": len(embeddings),
        "document_task": doc_task,
        "chunk_task": chunk_task
    }


################################################
### ingestion des documents sources et vérification des tâches Meilisearch
################################################
SOURCES_DIR = Path("donnees/sources_documentaires")

def load_documents(folder: Path = SOURCES_DIR) -> List[Document]:
    """Crée un `Document` par fichier Markdown du dossier."""
    documents = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip() if text else path.stem
        version = re.search(r"\bv(\d)\b", title)
        documents.append(
            Document(
                id=path.stem,
                text=text,
                metadata={
                    "source": path.name,
                    "title": title,
                    "sha": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "lang": "fr",
                    "version": f"v{version.group(1)}" if version else "all",
                },
            )
        )
    return documents


async def main() -> None:
    """Ingère les documents sources et vérifie les tâches Meilisearch."""
    documents = load_documents()
    if not documents:
        raise SystemExit(f"Aucun fichier .md dans {SOURCES_DIR}")

    result = await ingest_documents(documents)

    for key in ("document_task", "chunk_task"):
        task = meili_client.wait_for_task(result[key].task_uid, timeout_in_ms=60_000)
        if task.status != "succeeded":
            raise SystemExit(f"{key} : {task.status} - {task.error}")

    print(f"{result['indexed']} documents et {result['chunks_created']} fragments indexés.")


if __name__ == "__main__":
    asyncio.run(main())