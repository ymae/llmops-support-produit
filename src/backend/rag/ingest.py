"""Pipeline d'ingestion idempotent des données CSV et des guides Markdown (V2).

Ce module :
1. Initialise ou vérifie le schéma PostgreSQL + pgvector (`ensure_database_schema`).
2. Charge par upsert idempotent les 4 tables tabulaires (`clients`,
   `product_versions`, `sla_matrix`, `known_issues`).
3. Segmente les 5 guides Markdown (`chunk_markdown_document`) avec fil d'Ariane.
4. Calcule les vecteurs 384d par lots <= 32 avec cache Redis (`embedding:{md5}`).
5. Remplace les chunks par `document_id` de façon transactionnelle, incrémente
   `rag_corpus_version` dans Redis et journalise `rag_ingest_completed`.
"""

import csv
from pathlib import Path
import time
from typing import Optional

from pgvector import Vector
import psycopg
import redis

from src.backend.core.config import Settings, get_settings
from src.backend.core.schemas import IngestResponse
from src.backend.db.connection import get_db_connection
from src.backend.db.schema import ensure_database_schema
from src.backend.observability.logger import log_structured_event
from src.backend.rag.chunker import DocumentChunk, chunk_markdown_document
from src.backend.rag.embeddings import EmbeddingsClient


# Clé Redis versionnant le corpus afin d'invalider les recherches mises en cache
CORPUS_VERSION_REDIS_KEY: str = "rag_corpus_version"


def parse_bool_flag(raw_value: str) -> bool:
    """Convertit une chaîne CSV booléenne (`true`/`false`) en booléen Python.

    Args:
        raw_value: Valeur brute lue dans un fichier CSV.

    Returns:
        `True` si la chaîne normalisée vaut `'true'`, `'1'` ou `'yes'`, sinon `False`.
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
        Chaîne structurée prête pour le calcul d'embedding 384d.
    """
    return (
        f"{row['issue_id'].strip()} | "
        f"{row['component'].strip()} | "
        f"{row['title'].strip()} | "
        f"{row['symptoms'].strip()}"
    )


def load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    """Lit l'intégralité des lignes d'un fichier CSV encodé en UTF-8.

    Args:
        csv_path: Chemin vers le fichier CSV source.

    Returns:
        Liste de dictionnaires représentant chaque enregistrement CSV.

    Raises:
        FileNotFoundError: Si le fichier CSV cible est introuvable.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier CSV introuvable : {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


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
    """Insère ou met à jour de façon idempotente la table `known_issues` avec vecteurs 384d.

    Args:
        conn: Connexion PostgreSQL active dans la transaction courante.
        rows: Lignes chargées depuis `known_issues.csv`.
        embeddings: Vecteurs 384d alignés avec `rows`.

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
            Vector(vector),
        )
        for row, vector in zip(rows, embeddings, strict=True)
    ]
    with conn.cursor() as cur:
        cur.executemany(sql, params)
    return len(params)


def replace_document_chunks(
    conn: psycopg.Connection,
    chunks: list[DocumentChunk],
    embeddings: list[list[float]],
) -> int:
    """Remplace transactionnellement les chunks par `document_id` dans `document_chunks`.

    Supprime d'abord les anciens chunks pour chaque `document_id` ingéré afin
    d'assurer une idempotence stricte sans doublon ni chunk orphelin.

    Args:
        conn: Connexion PostgreSQL active dans la transaction courante.
        chunks: Liste complète des chunks documentaires à persister.
        embeddings: Vecteurs 384d alignés sur `chunks`.

    Returns:
        Nombre total de chunks insérés.

    Raises:
        ValueError: Si le nombre de chunks et d'embeddings diffère.
    """
    if len(chunks) != len(embeddings):
        raise ValueError("Désalignement entre les chunks documentaires et leurs embeddings.")

    document_ids = sorted({chunk.document_id for chunk in chunks})
    delete_sql = "DELETE FROM document_chunks WHERE document_id = %s;"
    insert_sql = """
        INSERT INTO document_chunks (
            document_id, source_file, product_version,
            title, chunk_index, content, embedding
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s);
    """

    with conn.cursor() as cur:
        # Purge ciblée par document_id dans la même transaction pour garantir zéro doublon
        for doc_id in document_ids:
            cur.execute(delete_sql, (doc_id,))

        insert_params = [
            (
                chunk.document_id,
                chunk.source_file,
                chunk.product_version,
                chunk.title,
                chunk.chunk_index,
                chunk.content,
                Vector(vector),
            )
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ]
        cur.executemany(insert_sql, insert_params)

    return len(chunks)


def bump_corpus_version(redis_url: str) -> int:
    """Incrémente le numéro de version du corpus dans Redis pour invalider les caches de recherche.

    Args:
        redis_url: URL de connexion au serveur Redis local.

    Returns:
        Nouvelle valeur entière de `rag_corpus_version` (`1` en repli fail-open).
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


def run_full_ingestion(
    settings: Optional[Settings] = None,
    embeddings_client: Optional[EmbeddingsClient] = None,
) -> IngestResponse:
    """Exécute le pipeline complet d'ingestion CSV + Markdown dans PostgreSQL et Redis.

    Args:
        settings: Instance de configuration `Settings` (optionnelle).
        embeddings_client: Client d'embeddings injectable (pratique pour les tests).

    Returns:
        Un objet `IngestResponse` détaillant les volumes traités et les hits/misses Redis.

    Raises:
        FileNotFoundError: Si un CSV ou le dossier `sources_documentaires` est absent.
        Exception: Propulse toute erreur SQL ou HTTP d'embeddings après journalisation.
    """
    start_time = time.perf_counter()
    active_settings = settings or get_settings()
    active_embedder = embeddings_client or EmbeddingsClient(settings=active_settings)

    data_root = Path(active_settings.data_dir)
    tabular_dir = data_root / "donnees_tabulaire"
    docs_dir = data_root / "sources_documentaires"

    # Chargement des 4 tables CSV métier
    clients_rows = load_csv_rows(tabular_dir / "clients.csv")
    versions_rows = load_csv_rows(tabular_dir / "product_versions.csv")
    sla_rows = load_csv_rows(tabular_dir / "sla_matrix.csv")
    known_issues_rows = load_csv_rows(tabular_dir / "known_issues.csv")

    # Découverte déterministe et chunking intelligent des 5 guides Markdown
    if not docs_dir.exists():
        raise FileNotFoundError(f"Répertoire documentaire introuvable : {docs_dir}")
    markdown_files = sorted(docs_dir.glob("*.md"))
    if not markdown_files:
        raise FileNotFoundError(f"Aucun fichier Markdown trouvé dans : {docs_dir}")

    all_chunks: list[DocumentChunk] = []
    for md_path in markdown_files:
        all_chunks.extend(
            chunk_markdown_document(
                file_path=md_path,
                chunk_size=active_settings.chunk_size,
                chunk_overlap=active_settings.chunk_overlap,
            )
        )

    # Calcul des vecteurs (incidents connus + chunks) par lots <= 32 avec cache Redis
    ki_texts = [build_known_issue_embedding_text(row) for row in known_issues_rows]
    chunk_texts = [chunk.content for chunk in all_chunks]
    all_texts = ki_texts + chunk_texts

    batch_result = active_embedder.embed_texts(all_texts)
    ki_embeddings = batch_result.embeddings[: len(ki_texts)]
    chunk_embeddings = batch_result.embeddings[len(ki_texts) :]

    # Persistance transactionnelle dans PostgreSQL + pgvector
    with get_db_connection(active_settings.rag_database_url, register_pgvector=False) as conn:
        ensure_database_schema(conn)
        clients_count = upsert_clients(conn, clients_rows)
        versions_count = upsert_product_versions(conn, versions_rows)
        sla_count = upsert_sla_matrix(conn, sla_rows)
        ki_count = upsert_known_issues(conn, known_issues_rows, ki_embeddings)
        chunks_count = replace_document_chunks(conn, all_chunks, chunk_embeddings)
        conn.commit()

    corpus_version = bump_corpus_version(active_settings.redis_url)
    duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    csv_counts = {
        "clients": clients_count,
        "product_versions": versions_count,
        "sla_matrix": sla_count,
        "known_issues": ki_count,
    }

    log_structured_event(
        event="rag_ingest_completed",
        message="Ingestion RAGOps V2 terminée avec succès dans PostgreSQL et Redis.",
        level="INFO",
        status_code=200,
        extra_data={
            "csv_counts": csv_counts,
            "markdown_documents_count": len(markdown_files),
            "chunks_created": chunks_count,
            "embeddings_total": len(all_texts),
            "embedding_cache_hits": batch_result.cache_hits,
            "embedding_cache_misses": batch_result.cache_misses,
            "embedding_batches": batch_result.batches_count,
            "corpus_version": corpus_version,
            "duration_ms": duration_ms,
        },
    )

    return IngestResponse(
        status="ok",
        csv_counts=csv_counts,
        markdown_documents_count=len(markdown_files),
        chunks_created=chunks_count,
        embeddings_total=len(all_texts),
        embedding_cache_hits=batch_result.cache_hits,
        embedding_cache_misses=batch_result.cache_misses,
        corpus_version=corpus_version,
        duration_ms=duration_ms,
    )


if __name__ == "__main__":
    summary = run_full_ingestion()
    print(summary.model_dump_json(indent=2))
