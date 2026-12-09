"""Tests unitaires et fonctionnels du pipeline d'ingestion RAGOps V2.

Vérifie :
1. Le chunking Markdown intelligent sur les 5 documents réels du corpus (`chunk_size`,
   `overlap`, préfixe fil d'Ariane, protection contre `#` dans les blocs de code et
   étiquetage strict `v2` / `v3` / `all`).
2. Les volumes et transformations déterministes des 4 CSV (`15` clients, `8` versions,
   `15` règles SLA, `13` incidents connus avec `affected_versions` et concaténation
   structurée).
3. Le découpage par lots <= 32 dans `EmbeddingsClient`, la mise en cache Redis
   `embedding:{md5}` et la tolérance aux pannes fail-open.
4. La sécurité Bearer (`401`/`403`) et le contrat `IngestResponse` sur `POST /api/v1/ingest`.
"""

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from src.backend.core.config import Settings
from src.backend.core.schemas import IngestResponse
from src.backend.rag.chunker import (
    chunk_markdown_document,
    resolve_document_version,
)
from src.backend.rag.embeddings import (
    EmbeddingsClient,
    compute_embedding_cache_key,
)
from src.backend.rag.ingest import (
    build_known_issue_embedding_text,
    load_csv_rows,
    parse_affected_versions,
)


class _FakeRedisPipeline:
    """Faux pipeline Redis en mémoire pour tester le cache `embedding:{md5}`."""

    def __init__(self, store: dict[str, str]) -> None:
        """Initialise le pipeline avec le dictionnaire de stockage partagé.

        Args:
            store: Dictionnaire simulant les clés/valeurs Redis.
        """
        self._store = store
        self._ops: list[tuple[str, str]] = []

    def setex(self, key: str, _ttl: int, value: str) -> None:
        """Enregistre une écriture différée dans le pipeline simulé.

        Args:
            key: Clé Redis cible.
            _ttl: Durée d'expiration ignorée en mémoire.
            value: Valeur JSON sérialisée.
        """
        self._ops.append((key, value))

    def execute(self) -> list[bool]:
        """Applique atomiquement les opérations accumulées dans le faux Redis.

        Returns:
            Liste de booléens confirmant chaque écriture.
        """
        for key, value in self._ops:
            self._store[key] = value
        return [True] * len(self._ops)


class _FakeRedisClient:
    """Faux client Redis en mémoire reproduisant `mget`, `pipeline` et `close`."""

    def __init__(self) -> None:
        """Initialise le stockage mémoire du faux serveur Redis."""
        self.store: dict[str, str] = {}

    def mget(self, keys: list[str]) -> list[str | None]:
        """Lit plusieurs clés dans le dictionnaire simulé.

        Args:
            keys: Liste ordonnée des clés recherchées.

        Returns:
            Liste alignée des valeurs trouvées ou `None`.
        """
        return [self.store.get(key) for key in keys]

    def pipeline(self) -> _FakeRedisPipeline:
        """Retourne un faux pipeline lié au dictionnaire de stockage.

        Returns:
            Une instance `_FakeRedisPipeline`.
        """
        return _FakeRedisPipeline(self.store)

    def close(self) -> None:
        """Ferme le faux client Redis (sans effet)."""
        return None


class _BrokenRedisClient:
    """Client Redis simulé levant une erreur réseau pour tester le mode fail-open."""

    def mget(self, _keys: list[str]) -> list[str | None]:
        """Simule une perte de connexion lors de la lecture Redis.

        Raises:
            ConnectionError: Systématiquement pour éprouver le mode fail-open.
        """
        raise ConnectionError("Redis temporairement indisponible")

    def pipeline(self) -> Any:
        """Simule une perte de connexion lors de l'écriture Redis.

        Raises:
            ConnectionError: Systématiquement pour éprouver le mode fail-open.
        """
        raise ConnectionError("Redis temporairement indisponible")

    def close(self) -> None:
        """Ferme le faux client Redis (sans effet)."""
        return None


def _make_fake_embedding_transport(
    batch_sizes_seen: list[int],
    dimension: int = 384,
) -> httpx.Client:
    """Construit un `httpx.Client` avec `MockTransport` enregistrant les tailles de lots.

    Args:
        batch_sizes_seen: Liste mutable collectant la taille de chaque appel HTTP.
        dimension: Dimension des vecteurs retournés (384).

    Returns:
        Un `httpx.Client` prêt à être injecté dans `EmbeddingsClient`.
    """

    def _handler(request: httpx.Request) -> httpx.Response:
        """Simule l'endpoint `/v1/embeddings` de LiteLLM Proxy."""
        body = json.loads(request.content.decode("utf-8"))
        inputs: list[str] = body["input"]
        batch_sizes_seen.append(len(inputs))
        data = [
            {
                "object": "embedding",
                "index": idx,
                "embedding": [round((idx + 1) * 0.001, 6)] * dimension,
            }
            for idx, _ in enumerate(inputs)
        ]
        return httpx.Response(
            status_code=200,
            json={"object": "list", "data": data, "model": body["model"]},
        )

    return httpx.Client(transport=httpx.MockTransport(_handler))


# ==============================================================================
# 1. Tests du Chunker Markdown et des Données Corpus Réelles
# ==============================================================================


def test_real_corpus_markdown_chunking_versions_and_breadcrumbs() -> None:
    """Vérifie le découpage des 5 guides Markdown réels, les fils d'Ariane et l'étanchéité v2/v3.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    docs_dir = Path("donnees/sources_documentaires")
    md_files = sorted(docs_dir.glob("*.md"))
    assert len(md_files) == 5

    expected_versions = {
        "guide_installation_v2.md": "v2",
        "guide_installation_v3.md": "v3",
        "release_notes_v3.md": "v3",
        "api_reference.md": "v3",
        "faq_erreurs_frequentes.md": "all",
    }

    all_chunks = []
    for md_file in md_files:
        assert resolve_document_version(md_file.name) == expected_versions[md_file.name]
        file_chunks = chunk_markdown_document(md_file, chunk_size=512, chunk_overlap=50)
        assert len(file_chunks) > 0
        for idx, chunk in enumerate(file_chunks):
            assert chunk.chunk_index == idx
            assert chunk.product_version == expected_versions[md_file.name]
            assert chunk.content.startswith(f"[{md_file.name} | {chunk.title}]")
        all_chunks.extend(file_chunks)

    # Le commentaire bash '# Linux' dans un bloc de code ne doit jamais devenir un titre de section
    faq_chunks = [c for c in all_chunks if c.source_file == "faq_erreurs_frequentes.md"]
    assert all("Linux" not in chunk.title for chunk in faq_chunks)
    assert any("TOTP.code refusé" in chunk.title and "ntpdate" in chunk.content for chunk in faq_chunks)

    # Le fil d'Ariane hiérarchique des release notes préserve la version parente (ex: v3.1.0)
    rn_chunks = [c for c in all_chunks if c.source_file == "release_notes_v3.md"]
    assert any("v3.1.0" in chunk.title and "KI-015" in chunk.content for chunk in rn_chunks)


def test_chunk_markdown_respects_size_and_sentence_overlap(tmp_path: Path) -> None:
    """Vérifie le respect de `chunk_size` et la présence du chevauchement `overlap` sur un long texte.

    Args:
        tmp_path: Répertoire temporaire fourni par `pytest`.

    Returns:
        None.
    """
    sample_md = tmp_path / "sample_v3.md"
    sentences = [
        f"Phrase technique numéro {idx} décrivant la configuration PostgreSQL et Redis."
        for idx in range(1, 16)
    ]
    sample_md.write_text("# Guide Test v3\n\n## Détails\n\n" + " ".join(sentences), encoding="utf-8")

    chunks = chunk_markdown_document(sample_md, chunk_size=260, chunk_overlap=60)
    assert len(chunks) >= 3
    assert chunks[0].product_version == "v3"
    assert all(len(chunk.content) <= 265 for chunk in chunks)

    # Vérifie que la fin du premier chunk recouvre le début du corps du deuxième chunk
    first_tail = chunks[0].content.splitlines()[-1][-25:]
    assert first_tail.split()[-1] in chunks[1].content


# ==============================================================================
# 2. Tests des Volumes CSV et de l'Enrichissement `known_issues`
# ==============================================================================


def test_real_csv_counts_and_known_issues_structuring() -> None:
    """Vérifie les volumes attendus des 4 CSV (15/8/15/13) et le formatage `known_issues`.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    tabular_dir = Path("donnees/donnees_tabulaire")
    clients = load_csv_rows(tabular_dir / "clients.csv")
    versions = load_csv_rows(tabular_dir / "product_versions.csv")
    sla = load_csv_rows(tabular_dir / "sla_matrix.csv")
    known_issues = load_csv_rows(tabular_dir / "known_issues.csv")

    assert len(clients) == 15
    assert len(versions) == 8
    assert len(sla) == 15
    assert len(known_issues) == 13

    ki_007 = next(row for row in known_issues if row["issue_id"] == "KI-007")
    assert parse_affected_versions(ki_007["affected_versions"]) == ["3.0.0", "3.1.0"]

    embed_text = build_known_issue_embedding_text(ki_007)
    assert "KI-007" in embed_text
    assert ki_007["component"] in embed_text
    assert ki_007["title"] in embed_text
    assert ki_007["symptoms"] in embed_text


# ==============================================================================
# 3. Tests du Client Embeddings (Lots <= 32, Cache Redis `embedding:{md5}`, Fail-Open)
# ==============================================================================


def test_embeddings_client_batches_max_32_and_caches_in_redis() -> None:
    """Vérifie le découpage en lots <= 32, l'écriture Redis `embedding:{md5}` et les hits au 2e appel.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    batch_sizes_seen: list[int] = []
    fake_redis = _FakeRedisClient()
    fake_http = _make_fake_embedding_transport(batch_sizes_seen)
    settings = Settings(
        embedding_batch_size=32,
        embedding_dimension=384,
        litellm_proxy_url="http://litellm-proxy:4000/v1",
        litellm_master_key="sk-test-key",
    )

    client = EmbeddingsClient(
        settings=settings,
        redis_client=fake_redis,
        http_client=fake_http,
    )

    texts = [f"Passage documentaire technique numéro {idx}" for idx in range(70)]

    # 1er appel : 70 misses -> 3 lots [32, 32, 6]
    first_result = client.embed_texts(texts)
    assert len(first_result.embeddings) == 70
    assert all(len(vec) == 384 for vec in first_result.embeddings)
    assert first_result.cache_hits == 0
    assert first_result.cache_misses == 70
    assert first_result.batches_count == 3
    assert batch_sizes_seen == [32, 32, 6]
    assert all(size <= 32 for size in batch_sizes_seen)
    assert compute_embedding_cache_key(texts[0]) in fake_redis.store

    # 2e appel sur les mêmes textes : 100 % servis depuis Redis sans appel HTTP
    batch_sizes_seen.clear()
    second_result = client.embed_texts(texts)
    assert len(second_result.embeddings) == 70
    assert second_result.cache_hits == 70
    assert second_result.cache_misses == 0
    assert second_result.batches_count == 0
    assert batch_sizes_seen == []


def test_embeddings_client_fail_open_when_redis_unavailable() -> None:
    """Vérifie que l'indisponibilité de Redis n'interrompt pas le calcul d'embeddings.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    batch_sizes_seen: list[int] = []
    fake_http = _make_fake_embedding_transport(batch_sizes_seen)
    client = EmbeddingsClient(
        settings=Settings(embedding_batch_size=32, embedding_dimension=384),
        redis_client=_BrokenRedisClient(),
        http_client=fake_http,
    )

    result = client.embed_texts(["Erreur SMTP_TLS=true en v3"])
    assert len(result.embeddings) == 1
    assert len(result.embeddings[0]) == 384
    assert result.cache_misses == 1
    assert batch_sizes_seen == [1]


# ==============================================================================
# 4. Tests de Sécurité & Contrat de la Route POST /api/v1/ingest
# ==============================================================================


@pytest.mark.asyncio
async def test_ingest_endpoint_security_and_success_contract(
    async_client: httpx.AsyncClient,
    valid_auth_headers: dict[str, str],
    read_json_logs: Callable[[], list[dict[str, Any]]],
) -> None:
    """Vérifie la protection Bearer (`401`/`403`) et la réponse nominale `IngestResponse`.

    Args:
        async_client: Client HTTP asynchrone branché sur FastAPI.
        valid_auth_headers: En-tête Bearer valide de test.
        read_json_logs: Utilitaire de lecture du log JSONL isolé.

    Returns:
        None.
    """
    # Sans jeton -> HTTP 401
    unauth_res = await async_client.post("/api/v1/ingest")
    assert unauth_res.status_code == 401

    # Jeton invalide -> HTTP 403
    bad_res = await async_client.post(
        "/api/v1/ingest",
        headers={"Authorization": "Bearer mauvais-jeton"},
    )
    assert bad_res.status_code == 403

    mocked_summary = IngestResponse(
        status="ok",
        csv_counts={
            "clients": 15,
            "product_versions": 8,
            "sla_matrix": 15,
            "known_issues": 13,
        },
        markdown_documents_count=5,
        chunks_created=42,
        embeddings_total=55,
        embedding_cache_hits=0,
        embedding_cache_misses=55,
        corpus_version=1,
        duration_ms=125.4,
    )

    with patch(
        "src.backend.api.main.run_full_ingestion",
        return_value=mocked_summary,
    ) as mock_ingest:
        ok_res = await async_client.post("/api/v1/ingest", headers=valid_auth_headers)

    assert ok_res.status_code == 200
    mock_ingest.assert_called_once()
    parsed = IngestResponse.model_validate(ok_res.json())
    assert parsed.csv_counts == {
        "clients": 15,
        "product_versions": 8,
        "sla_matrix": 15,
        "known_issues": 13,
    }
    assert parsed.markdown_documents_count == 5
    assert parsed.chunks_created == 42

    logs = read_json_logs()
    assert [entry["event"] for entry in logs] == [
        "auth_missing_token",
        "auth_invalid_token",
    ]
