import asyncio
import csv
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
    """Intège les documents dans Meilisearch avec chunking + embeddings."""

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
### ingestion des documents *.md
################################################
SOURCES_DIR = Path("donnees/sources_documentaires")

def load_md_documents(folder: Path = SOURCES_DIR) -> List[Document]:
    """Crée un Document par fichier Markdown du répertoire donnees/sources_documentaires."""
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

################################################
### ingestion des documents *.csv
################################################
TABLES_DIR = Path("donnees/donnees_tabulaire")
# Fichiers à indexer -> colonne identifiant
CSV_SOURCES = {"known_issues.csv": "issue_id", "tickets.csv": "ticket_id"}
# La connaissance est indépendante du client : son identifiant n'est pas indexé
EXCLUDED_COLUMNS = {"client_id"}


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_csv_documents(folder: Path = TABLES_DIR) -> List[Document]:
    """Crée un Document par ligne des CSV du répertoire donnees/donnees_tabulaire."""
    known_issues = {row["issue_id"]: row for row in _read_csv(folder / "known_issues.csv")}
    documents = []
    for filename, id_column in CSV_SOURCES.items():
        for row in _read_csv(folder / filename):
            row_id = row[id_column]
            title = f"{row_id} - {row['title']}"
            data = {k: v for k, v in row.items() if k not in EXCLUDED_COLUMNS}
            # Dans le cadre d'un ticket (tickets.csv) qui ne contient pas la solution : on la récupère de known_issues de knwown_issues.csv
            issue = known_issues.get(row.get("resolution_id", ""))

            if issue:
                data["workaround"] = issue["workaround"]
                data["fixed_in_version"] = issue["fixed_in_version"]
            
            # transforme le dictionnaire en texte
            fields = "\n".join(f"{key} : {value}" for key, value in data.items())
            text = f"# {title}\n\n{fields}"

            versions = row.get("affected_versions") or row.get("product_version", "")  # selon qu'on parse le fichier know_issues.csv ou tickets.csv
           
            # liste les versions : un filtre sur l'une d'elles retrouve le document
            list_versions = [v for v in versions.split("|") if v]
            documents.append(
                Document(
                    id=row_id,
                    text=text,
                    metadata={
                        "source": filename,
                        "title": title,
                        "sha": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "lang": "fr",
                        "version": list_versions or ["all"],
                    },
                )
            )
    return documents


async def main() -> None:
    """Ingère les documents sources et indexe dans Meilisearch."""
    documents = load_md_documents() + load_csv_documents()
    if not documents:
        raise SystemExit("Aucun document à ingérer.")

    result = await ingest_documents(documents)

    for key in ("document_task", "chunk_task"):
        task = meili_client.wait_for_task(result[key].task_uid, timeout_in_ms=60000)
        if task.status != "succeeded":
            raise SystemExit(f"{key} : {task.status} - {task.error}")

    print(f"{result['indexed']} documents et {result['chunks_created']} fragments indexés.")


if __name__ == "__main__":
    asyncio.run(main())