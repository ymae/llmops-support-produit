"""Pipeline d'ingestion idempotent V2 : PostgreSQL (métadonnées) + Meilisearch (RAG).

Ce module orchestre :
1. Le chargement des 4 tables CSV métier (`clients`, `product_versions`, `sla_matrix`,
   `known_issues`) et leurs upserts idempotents dans PostgreSQL standard.
2. Le chargement des guides Markdown (`.md`) et des documents CSV (`known_issues.csv`,
   `tickets.csv` enrichi par jointure `resolution_id` et anonymisé par exclusion de `client_id`).
3. La génération d'embeddings via LiteLLM/TEI (`input_type="passage"`) et l'indexation
   dans les index Meilisearch (`documents` et `chunks`).
"""

import asyncio
from collections.abc import Awaitable, Callable
import csv
from datetime import datetime
import hashlib
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional

import psycopg
import redis

from src.backend.core.chunking import chunk_markdown
from src.backend.core.clients import meili_client
from src.backend.core.config import Settings, get_settings
from src.backend.core.embeddings import generate_embeddings
from src.backend.core.schemas import Document, IngestResponse
from src.backend.db.connection import get_db_connection
from src.backend.db.schema import ensure_database_schema
from src.backend.observability.logger import log_structured_event


# Répertoires par défaut conservés pour la rétrocompatibilité des appels directs
SOURCES_DIR = Path("donnees/sources_documentaires")
TABLES_DIR = Path("donnees/donnees_tabulaire")

# Fichiers CSV indexés dans Meilisearch -> colonne servant d'identifiant documentaire
CSV_SOURCES = {"known_issues.csv": "issue_id", "tickets.csv": "ticket_id"}

# La connaissance support est anonymisée : l'identifiant client n'est jamais indexé dans Meilisearch
EXCLUDED_COLUMNS = {"client_id"}

# Clé Redis versionnant le corpus documentaire
CORPUS_VERSION_REDIS_KEY: str = "rag_corpus_version"


def parse_bool_flag(raw_value: str) -> bool:
    """Convertit une chaîne CSV booléenne (`true`/`false`) en booléen Python.

    Args:
        raw_value: Valeur brute lue dans un fichier CSV.

    Returns:
        `True` si la chaîne normalisée vaut `'true'`, `'1'`, `'yes'` ou `'oui'`, sinon `False`.
    """
    return raw_value.strip().lower() in {"true", "1", "yes", "oui"}


def parse_affected_versions(raw_versions: str) -> list[str]:
    """Découpe le champ `affected_versions` d'un incident connu sur le séparateur `|`.

    Args:
        raw_versions: Chaîne brute issue de `known_issues.csv` (ex: `2.3.5|2.4.0|2.4.2`).

    Returns:
        Liste nettoyée des versions affectées (ex: `['2.3.5', '2.4.0', '2.4.2']`).
    """
    return [part.strip() for part in raw_versions.split("|") if part.strip()]


def build_known_issue_embedding_text(row: dict[str, str]) -> str:
    """Construit la chaîne structurée utilisée pour vectoriser un incident connu.

    Concatène `issue_id`, `component`, `title` et `symptoms` afin d'aligner le
    matching sémantique avec le vocabulaire technique et les symptômes clients.

    Args:
        row: Ligne dictionnaire extraite de `known_issues.csv`.

    Returns:
        Chaîne structurée prête pour le calcul d'embedding.
    """
    return (
        f"{row['issue_id'].strip()} | "
        f"{row['component'].strip()} | "
        f"{row['title'].strip()} | "
        f"{row['symptoms'].strip()}"
    )


def _read_csv(path: Path) -> List[Dict[str, str]]:
    """Lit toutes les lignes d'un fichier CSV UTF-8 sous forme de dictionnaires.

    Args:
        path: Chemin du fichier CSV à charger.

    Returns:
        Liste des enregistrements CSV sous forme de dictionnaires.

    Raises:
        FileNotFoundError: Si le fichier CSV cible est introuvable.
    """
    if not path.exists():
        raise FileNotFoundError(f"Fichier CSV introuvable : {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    """Lit l'intégralité des lignes d'un fichier CSV encodé en UTF-8.

    Args:
        csv_path: Chemin vers le fichier CSV source.

    Returns:
        Liste de dictionnaires représentant chaque enregistrement CSV.

    Raises:
        FileNotFoundError: Si le fichier CSV cible est introuvable.
    """
    return _read_csv(csv_path)


def upsert_clients(conn: psycopg.Connection, rows: list[dict[str, str]]) -> int:
    """Insère ou met à jour de façon idempotente la table `clients`.

    Args:
        conn: Connexion PostgreSQL active dans la transaction courante.
        rows: Lignes chargées depuis `clients.csv`.

    Returns:
        Nombre de lignes traitées dans `clients`.
    """
    sql = """
        INSERT INTO clients (
            client_id, company_name, industry, contract_type,
            product_version, sla_tier, employees, onboarding_date
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (client_id) DO UPDATE SET
            company_name = EXCLUDED.company_name,
            industry = EXCLUDED.industry,
            contract_type = EXCLUDED.contract_type,
            product_version = EXCLUDED.product_version,
            sla_tier = EXCLUDED.sla_tier,
            employees = EXCLUDED.employees,
            onboarding_date = EXCLUDED.onboarding_date;
    """
    params = [
        (
            row["client_id"].strip(),
            row["company_name"].strip(),
            row["industry"].strip(),
            row["contract_type"].strip(),
            row["product_version"].strip(),
            row["sla_tier"].strip(),
            int(row["employees"]),
            row["onboarding_date"].strip(),
        )
        for row in rows
    ]
    with conn.cursor() as cur:
        cur.executemany(sql, params)
    return len(params)


def upsert_product_versions(conn: psycopg.Connection, rows: list[dict[str, str]]) -> int:
    """Insère ou met à jour de façon idempotente la table `product_versions`.

    Args:
        conn: Connexion PostgreSQL active dans la transaction courante.
        rows: Lignes chargées depuis `product_versions.csv`.

    Returns:
        Nombre de lignes traitées dans `product_versions`.
    """
    sql = """
        INSERT INTO product_versions (
            version_id, version_name, release_date, status, lts, breaking_changes
        )
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (version_id) DO UPDATE SET
            version_name = EXCLUDED.version_name,
            release_date = EXCLUDED.release_date,
            status = EXCLUDED.status,
            lts = EXCLUDED.lts,
            breaking_changes = EXCLUDED.breaking_changes;
    """
    params = [
        (
            row["version_id"].strip(),
            row["version_name"].strip(),
            row["release_date"].strip(),
            row["status"].strip(),
            parse_bool_flag(row["lts"]),
            parse_bool_flag(row["breaking_changes"]),
        )
        for row in rows
    ]
    with conn.cursor() as cur:
        cur.executemany(sql, params)
    return len(params)


def upsert_sla_matrix(conn: psycopg.Connection, rows: list[dict[str, str]]) -> int:
    """Insère ou met à jour de façon idempotente la table `sla_matrix`.

    Args:
        conn: Connexion PostgreSQL active dans la transaction courante.
        rows: Lignes chargées depuis `sla_matrix.csv`.

    Returns:
        Nombre de lignes traitées dans `sla_matrix`.
    """
    sql = """
        INSERT INTO sla_matrix (
            sla_tier, severity, first_response_hours,
            resolution_target_hours, escalation_hours
        )
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (sla_tier, severity) DO UPDATE SET
            first_response_hours = EXCLUDED.first_response_hours,
            resolution_target_hours = EXCLUDED.resolution_target_hours,
            escalation_hours = EXCLUDED.escalation_hours;
    """
    params = [
        (
            row["sla_tier"].strip(),
            row["severity"].strip(),
            float(row["first_response_hours"]),
            float(row["resolution_target_hours"]),
            float(row["escalation_hours"]),
        )
        for row in rows
    ]
    with conn.cursor() as cur:
        cur.executemany(sql, params)
    return len(params)


def upsert_known_issues(
    conn: psycopg.Connection,
    rows: list[dict[str, str]],
    embeddings: list[list[float]],
) -> int:
    """Insère ou met à jour de façon idempotente la table `known_issues`.

    Stocke les vecteurs d'embedding au format `list[float]` natif compatible avec
    la colonne PostgreSQL `DOUBLE PRECISION[]`.

    Args:
        conn: Connexion PostgreSQL active dans la transaction courante.
        rows: Lignes chargées depuis `known_issues.csv`.
        embeddings: Vecteurs d'embedding alignés avec `rows`.

    Returns:
        Nombre de lignes traitées dans `known_issues`.

    Raises:
        ValueError: Si le nombre de vecteurs ne correspond pas au nombre de lignes.
    """
    if len(rows) != len(embeddings):
        raise ValueError("Désalignement entre les lignes known_issues et leurs embeddings.")

    sql = """
        INSERT INTO known_issues (
            issue_id, affected_versions, component, title,
            symptoms, workaround, fixed_in_version, severity, embedding
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (issue_id) DO UPDATE SET
            affected_versions = EXCLUDED.affected_versions,
            component = EXCLUDED.component,
            title = EXCLUDED.title,
            symptoms = EXCLUDED.symptoms,
            workaround = EXCLUDED.workaround,
            fixed_in_version = EXCLUDED.fixed_in_version,
            severity = EXCLUDED.severity,
            embedding = EXCLUDED.embedding;
    """
    params = [
        (
            row["issue_id"].strip(),
            parse_affected_versions(row["affected_versions"]),
            row["component"].strip(),
            row["title"].strip(),
            row["symptoms"].strip(),
            row["workaround"].strip(),
            row["fixed_in_version"].strip(),
            row["severity"].strip(),
            [float(coord) for coord in vector],
        )
        for row, vector in zip(rows, embeddings, strict=True)
    ]
    with conn.cursor() as cur:
        cur.executemany(sql, params)
    return len(params)


async def ingest_documents(
    documents: List[Document],
    embedder: Optional[Callable[..., Awaitable[List[List[float]]]]] = None,
) -> Dict[str, Any]:
    """Ingère les documents dans Meilisearch avec chunking Markdown et vectorisation TEI.

    Args:
        documents: Liste de documents Pydantic à découper et indexer.
        embedder: Fonction asynchrone de génération d'embeddings (injectable pour les tests).

    Returns:
        Dictionnaire récapitulant les compteurs d'indexation et les tâches Meilisearch.
    """
    active_settings = get_settings()
    active_embedder = embedder or generate_embeddings
    doc_index = meili_client.get_index(active_settings.MEILI_INDEX)
    chunks_index = meili_client.get_index(active_settings.CHUNKS_INDEX)

    processed_docs: list[dict[str, Any]] = []
    processed_chunks: list[dict[str, Any]] = []
    all_chunk_texts: list[str] = []

    for doc in documents:
        # Document complet conservé dans l'index principal
        proc_doc = {
            "id": doc.id,
            "text": doc.text,
            "content": doc.text,
            "title": doc.metadata.get("title", doc.id),
            "source": doc.metadata.get("source", doc.id),
            "metadata": doc.metadata,
            "indexed_at": datetime.now().isoformat(),
            "chunk_count": 0,
        }

        # Découpage sémantique par sections sans rupture des blocs de code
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
                "indexed_at": datetime.now().isoformat(),
            }
            processed_chunks.append(proc_chunk)
            all_chunk_texts.append(content)

        processed_docs.append(proc_doc)

    # Génération des vecteurs de passages via LiteLLM/TEI
    log_structured_event(
        event="ingestion_embeddings_started",
        message="Génération des embeddings des fragments.",
        extra_data={"chunks_count": len(all_chunk_texts)},
    )
    embeddings = (
        await active_embedder(all_chunk_texts, input_type="passage")
        if all_chunk_texts
        else []
    )

    if len(embeddings) == len(all_chunk_texts):
        for i, chunk in enumerate(processed_chunks):
            chunk["_vectors"] = {"default": [float(coord) for coord in embeddings[i]]}
    else:
        log_structured_event(
            event="ingestion_embedding_mismatch",
            message="Nombre de vecteurs incohérent, fragments indexés sans vecteur.",
            level="WARNING",
        )
        for chunk in processed_chunks:
            chunk["_vectors"] = {"default": None}

    # Insertion asynchrone dans les deux index Meilisearch
    doc_task = doc_index.add_documents(processed_docs)
    chunk_task = (
        chunks_index.add_documents(processed_chunks) if processed_chunks else None
    )

    return {
        "indexed": len(processed_docs),
        "chunks_created": len(processed_chunks),
        "embeddings_generated": len(embeddings),
        "document_task": doc_task,
        "chunk_task": chunk_task,
    }


def load_md_documents(folder: Optional[Path] = None) -> List[Document]:
    """Crée un `Document` par fichier Markdown du répertoire documentaire.

    Args:
        folder: Répertoire contenant les fichiers `.md`. Résolu depuis `get_settings().data_dir`
            si omis.

    Returns:
        Liste ordonnée des documents Markdown chargés avec leurs métadonnées de version.

    Raises:
        FileNotFoundError: Si le répertoire cible est introuvable.
    """
    target_folder = (
        folder
        if folder is not None
        else Path(get_settings().data_dir) / "sources_documentaires"
    )
    if not target_folder.exists():
        raise FileNotFoundError(f"Répertoire documentaire introuvable : {target_folder}")

    documents: list[Document] = []
    for path in sorted(target_folder.glob("*.md")):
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


def load_csv_documents(folder: Optional[Path] = None) -> List[Document]:
    """Crée un `Document` anonymisé par ligne de `known_issues.csv` et `tickets.csv`.

    Enrichit chaque ticket résolu via jointure sur `resolution_id` avec `known_issues.csv`
    (`workaround` et `fixed_in_version`) tout en excluant strictement `client_id`.

    Args:
        folder: Répertoire contenant les fichiers CSV. Résolu depuis `get_settings().data_dir`
            si omis.

    Returns:
        Liste des documents construits pour l'indexation Meilisearch.

    Raises:
        FileNotFoundError: Si `known_issues.csv` ou `tickets.csv` est introuvable.
    """
    target_folder = (
        folder
        if folder is not None
        else Path(get_settings().data_dir) / "donnees_tabulaire"
    )
    known_issues = {
        row["issue_id"]: row for row in _read_csv(target_folder / "known_issues.csv")
    }
    documents: list[Document] = []
    for filename, id_column in CSV_SOURCES.items():
        for row in _read_csv(target_folder / filename):
            row_id = row[id_column]
            title = f"{row_id} - {row['title']}"
            # Suppression explicite de client_id afin de préserver l'anonymisation
            data = {k: v for k, v in row.items() if k not in EXCLUDED_COLUMNS}

            # Enrichissement des tickets historiques via jointure sur known_issues.csv
            issue = known_issues.get(row.get("resolution_id", ""))
            if issue:
                data["workaround"] = issue["workaround"]
                data["fixed_in_version"] = issue["fixed_in_version"]

            fields = "\n".join(f"{key} : {value}" for key, value in data.items())
            text = f"# {title}\n\n{fields}"

            versions = row.get("affected_versions") or row.get("product_version", "")
            list_versions = [v.strip() for v in versions.split("|") if v.strip()]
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


def bump_corpus_version(redis_url: str) -> int:
    """Incrémente le numéro de version du corpus dans Redis (mode fail-open).

    Args:
        redis_url: URL de connexion au serveur Redis local.

    Returns:
        Nouvelle valeur entière de `rag_corpus_version` (`1` en repli si Redis échoue).
    """
    client: Optional[redis.Redis] = None
    try:
        client = redis.Redis.from_url(
            redis_url,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
            decode_responses=True,
        )
        return int(client.incr(CORPUS_VERSION_REDIS_KEY))
    except Exception as exc:
        log_structured_event(
            event="redis_corpus_version_warning",
            message=f"Incrémentation rag_corpus_version ignorée (fail-open) : {exc}",
            level="WARNING",
        )
        return 1
    finally:
        if client is not None:
            client.close()


async def run_full_ingestion(
    settings: Optional[Settings] = None,
    db_connection_factory: Optional[Callable[[], Any]] = None,
    embedder: Optional[Callable[..., Awaitable[list[list[float]]]]] = None,
    meili_ingest_fn: Optional[Callable[[list[Document]], Awaitable[dict[str, Any]]]] = None,
) -> IngestResponse:
    """Exécute le pipeline complet d'ingestion V2 (PostgreSQL + Meilisearch).

    Charge les 4 CSV métier (`clients.csv`, `product_versions.csv`, `sla_matrix.csv`,
    `known_issues.csv`), génère les embeddings `known_issues` (`input_type="passage"`),
    initialise le schéma et réalise les 4 upserts transactionnels dans PostgreSQL, puis
    ingère les guides Markdown et les documents CSV anonymisés dans Meilisearch.

    Args:
        settings: Configuration `Settings` injectable (optionnelle).
        db_connection_factory: Fabrique de connexion PostgreSQL injectable (tests).
        embedder: Fonction asynchrone d'embeddings injectable (tests).
        meili_ingest_fn: Fonction d'ingestion Meilisearch injectable (tests).

    Returns:
        Un `IngestResponse` détaillant les volumes traités et la durée d'exécution.

    Raises:
        FileNotFoundError: Si un fichier CSV ou le répertoire Markdown est absent.
        RuntimeError: Si une tâche d'indexation Meilisearch échoue.
    """
    start_time = time.perf_counter()
    active_settings = settings or get_settings()
    active_embedder = embedder or generate_embeddings
    active_db_factory = db_connection_factory or (
        lambda: get_db_connection(active_settings.POSTGRES_URI)
    )

    data_root = Path(active_settings.data_dir)
    tabular_dir = data_root / "donnees_tabulaire"
    docs_dir = data_root / "sources_documentaires"

    # 1. Chargement des 4 tables CSV métier pour PostgreSQL
    clients_rows = load_csv_rows(tabular_dir / "clients.csv")
    versions_rows = load_csv_rows(tabular_dir / "product_versions.csv")
    sla_rows = load_csv_rows(tabular_dir / "sla_matrix.csv")
    known_issues_rows = load_csv_rows(tabular_dir / "known_issues.csv")

    # 2. Chargement des guides Markdown et des documents CSV anonymisés pour Meilisearch
    md_documents = load_md_documents(folder=docs_dir)
    if not md_documents:
        raise FileNotFoundError(f"Aucun fichier Markdown trouvé dans : {docs_dir}")
    csv_documents = load_csv_documents(folder=tabular_dir)
    all_documents = md_documents + csv_documents

    # 3. Vectorisation des incidents connus avec input_type="passage"
    ki_texts = [build_known_issue_embedding_text(row) for row in known_issues_rows]
    ki_embeddings = (
        await active_embedder(ki_texts, input_type="passage") if ki_texts else []
    )

    # 4. Initialisation schéma et upserts idempotents en transaction PostgreSQL
    with active_db_factory() as conn:
        ensure_database_schema(conn)
        clients_count = upsert_clients(conn, clients_rows)
        versions_count = upsert_product_versions(conn, versions_rows)
        sla_count = upsert_sla_matrix(conn, sla_rows)
        ki_count = upsert_known_issues(conn, known_issues_rows, ki_embeddings)
        conn.commit()

    # 5. Ingestion Meilisearch (.md + known_issues.csv + tickets.csv anonymisé)
    if meili_ingest_fn is not None:
        meili_result = await meili_ingest_fn(all_documents)
    else:
        meili_result = await ingest_documents(all_documents, embedder=active_embedder)

    # Attente synchrone des tâches Meilisearch lorsque présentes
    for key in ("document_task", "chunk_task"):
        task_ref = meili_result.get(key)
        if task_ref is None:
            continue
        task_uid = getattr(task_ref, "task_uid", None)
        if task_uid is None and isinstance(task_ref, dict):
            task_uid = task_ref.get("taskUid") or task_ref.get("task_uid")
        if task_uid is not None:
            task = meili_client.wait_for_task(task_uid, timeout_in_ms=60000)
            status = getattr(task, "status", "succeeded")
            if status != "succeeded":
                raise RuntimeError(
                    f"Échec de la tâche Meilisearch {key} : {status} - {getattr(task, 'error', '')}"
                )

    corpus_version = bump_corpus_version(active_settings.REDIS_URL)
    duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    csv_counts = {
        "clients": clients_count,
        "product_versions": versions_count,
        "sla_matrix": sla_count,
        "known_issues": ki_count,
    }
    meili_docs_indexed = int(meili_result.get("indexed", len(all_documents)))
    chunks_created = int(meili_result.get("chunks_created", 0))
    meili_embeddings = int(meili_result.get("embeddings_generated", 0))
    embeddings_total = len(ki_embeddings) + meili_embeddings

    log_structured_event(
        event="rag_ingest_completed",
        message="Ingestion RAGOps V2 terminée avec succès dans PostgreSQL et Meilisearch.",
        level="INFO",
        status_code=200,
        extra_data={
            "csv_counts": csv_counts,
            "markdown_documents_count": len(md_documents),
            "meilisearch_documents_indexed": meili_docs_indexed,
            "chunks_created": chunks_created,
            "embeddings_total": embeddings_total,
            "corpus_version": corpus_version,
            "duration_ms": duration_ms,
        },
    )

    return IngestResponse(
        status="ok",
        csv_counts=csv_counts,
        markdown_documents_count=len(md_documents),
        meilisearch_documents_indexed=meili_docs_indexed,
        chunks_created=chunks_created,
        embeddings_total=embeddings_total,
        embedding_cache_hits=0,
        embedding_cache_misses=embeddings_total,
        corpus_version=corpus_version,
        duration_ms=duration_ms,
    )


async def main() -> None:
    """Point d'entrée CLI asynchrone exécutant le pipeline complet d'ingestion V2."""
    summary = await run_full_ingestion()
    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
