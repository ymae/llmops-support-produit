"""Tests unitaires et fonctionnels du workflow RAGOps V2, de Langfuse V2 et de `/metrics`.

Vérifie de manière 100 % déterministe et hors-ligne :
1. Les scénarios métier inspirés du Golden Dataset :
   - `GD-01` (`CLI-003` + `KI-007`),
   - `GD-02` (`CLI-011` `2.4.2` `maintenance_only` + avertissement `31/12/2024`),
   - `GD-03` (`CLI-004` `PLATINUM` + `KI-015 CRITICAL`) vs `GOLD + KI-011`,
   - `GD-04` (`end_of_life` + absence de faux positif `KI` sur erreur 403),
   - `GD-05` (faille de sécurité `Viewer` / confidentialité -> escalade + `sources=[]`),
   - `GD-06` (question purement how-to sans faux positif `KI-016`),
   - `GD-07` (question tarifaire hors-périmètre -> escalade + `sources=[]`),
   - absence de source fiable (`max_cosine_score < threshold`).
2. Le workflow asynchrone `run_rag_workflow` (Étape A/B/C et mode fail-open TEI).
3. La trace Langfuse V2 unifiée (3 Spans + `get_langchain_handler` + `finalize_v2_langfuse_trace` + fail-open).
4. L'appel bout-en-bout `POST /api/v1/chat` avec `RAG_ENABLED=true` et l'incrémentation
   de `api_requests_total` exposée par `GET /metrics`.
"""

from datetime import date
import re
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.backend.core.config import Settings, get_settings
from src.backend.core.rerank_service import RetrievedChunk
from src.backend.core.schemas import (
    ChatRequest,
    ChatResponse,
    OperatorRole,
    SeverityLevel,
)
from src.backend.core.search_service import RetrievalResult
from src.backend.core.workflow import (
    build_deduplicated_sources,
    evaluate_v2_escalation_and_refusal,
    match_known_issues,
    run_rag_workflow,
)
from src.backend.db.repository import (
    ClientProfile,
    DeterministicLookupBundle,
    KnownIssueRecord,
    ProductVersionInfo,
    SlaTarget,
)
from src.backend.observability.langfuse_client import (
    create_v2_langfuse_trace,
    finalize_v2_langfuse_trace,
)


def _make_chat_request(
    client_id: str = "CLI-003",
    severity: SeverityLevel = SeverityLevel.MEDIUM,
    message: str = "ImportError: cannot import name 'DataConnector' from 'nexus.core'.",
) -> ChatRequest:
    """Construit un objet `ChatRequest` valide pour les tests du workflow V2.

    Args:
        client_id: Identifiant client cible (`CLI-001`..`CLI-015`).
        severity: Niveau de criticité du ticket.
        message: Texte du ticket ou question de l'opérateur.

    Returns:
        Une instance `ChatRequest` validée.
    """
    return ChatRequest(
        session_id="sess-v2-test",
        operator_id="agent",
        operator_role=OperatorRole.AGENT,
        client_id=client_id,
        severity=severity,
        message=message,
        history=[],
    )


def _make_ki_record(
    issue_id: str,
    title: str,
    symptoms: str,
    component: str = "core",
    workaround: str = "Workaround officiel",
    fixed_in: str = "3.1.1",
    severity: str = "HIGH",
    affected_versions: list[str] | None = None,
    embedding: list[float] | None = None,
    fts_score: float = 0.0,
) -> KnownIssueRecord:
    """Construit un `KnownIssueRecord` simulé issu de PostgreSQL.

    Args:
        issue_id: Code de l'incident connu (`KI-xxx`).
        title: Intitulé de l'incident.
        symptoms: Description des symptômes.
        component: Composant logiciel impacté.
        workaround: Solution de contournement officielle.
        fixed_in: Version cible du correctif.
        severity: Niveau de sévérité répertorié.
        affected_versions: Liste des versions logicielles affectées.
        embedding: Vecteur d'embedding simulé.
        fts_score: Score lexical PostgreSQL simulé.

    Returns:
        Une instance `KnownIssueRecord`.
    """
    return KnownIssueRecord(
        issue_id=issue_id,
        affected_versions=affected_versions or ["3.0.0", "3.1.0"],
        component=component,
        title=title,
        symptoms=symptoms,
        workaround=workaround,
        fixed_in_version=fixed_in,
        severity=severity,
        embedding=embedding or [0.0, 1.0, 0.0],
        fts_score=fts_score,
    )


def _make_bundle(
    client_id: str = "CLI-003",
    company_name: str = "CloudBridge",
    contract_type: str = "Enterprise",
    product_version: str = "3.1.0",
    version_status: str = "current",
    sla_tier: str = "GOLD",
    severity: str = "MEDIUM",
    ki_list: list[KnownIssueRecord] | None = None,
) -> DeterministicLookupBundle:
    """Construit un `DeterministicLookupBundle` complet pour les tests hors-ligne.

    Args:
        client_id: Identifiant client.
        company_name: Raison sociale de l'entreprise.
        contract_type: Type d'offre commerciale.
        product_version: Version déployée chez le client.
        version_status: Statut cycle de vie (`current`, `supported`, `maintenance_only`, `end_of_life`).
        sla_tier: Niveau SLA (`PLATINUM`, `GOLD`, `SILVER`, `BRONZE`).
        severity: Sévérité du ticket.
        ki_list: Liste des incidents connus candidats pour la version.

    Returns:
        Un objet `DeterministicLookupBundle`.
    """
    return DeterministicLookupBundle(
        client=ClientProfile(
            client_id=client_id,
            company_name=company_name,
            industry="IT Services",
            contract_type=contract_type,
            product_version=product_version,
            sla_tier=sla_tier,
            employees=500,
            onboarding_date=date(2022, 1, 1),
        ),
        version=ProductVersionInfo(
            version_id="VER-006",
            version_name=product_version,
            release_date=date(2024, 2, 1),
            status=version_status,
            lts=True,
            breaking_changes=False,
        ),
        sla=SlaTarget(
            sla_tier=sla_tier,
            severity=severity,
            first_response_hours=4.0,
            resolution_target_hours=16.0,
            escalation_hours=8.0,
        ),
        version_known_issues=ki_list or [],
    )


def _make_retrieval_result(
    source: str = "faq_erreurs_frequentes.md",
    version: str = "all",
    cosine_score: float = 0.85,
) -> RetrievalResult:
    """Construit un `RetrievalResult` contenant un `RetrievedChunk` simulé.

    Args:
        source: Nom du fichier source du chunk.
        version: Branche de version (`v2`, `v3`, `all`).
        cosine_score: Score cosinus simulé.

    Returns:
        Un objet `RetrievalResult`.
    """
    doc_id = source.replace(".md", "")
    return RetrievalResult(
        chunks=[
            RetrievedChunk(
                id=f"{doc_id}-chunk-0",
                document_id=doc_id,
                source=source,
                title="Section Test",
                chunk_index=0,
                content=f"[{source} | Section Test]\nContenu vérifié pour {version}.",
                version=version,
                meili_ranking_score=cosine_score,
                cosine_score=cosine_score,
            )
        ],
        search_method="hybrid+cosine_rerank",
        version_branch="v2" if version == "v2" else "v3",
        candidates_count=5,
    )


def _extract_chat_200_metric_value(metrics_body: str) -> float:
    """Extrait la valeur du compteur `api_requests_total` pour `POST /api/v1/chat` (`200`).

    Args:
        metrics_body: Texte brut exposé par la route `GET /metrics`.

    Returns:
        La valeur courante du compteur Prometheus, ou `0.0` si non encore initialisé.
    """
    pattern = re.compile(
        r'^api_requests_total\{[^}]*endpoint="/api/v1/chat"[^}]*method="POST"[^}]*status_code="200"[^}]*\}\s+([0-9.eE+-]+)$',
        re.MULTILINE,
    )
    match = pattern.search(metrics_body)
    return float(match.group(1)) if match else 0.0


# ==============================================================================
# 1. Scénarios métier du Golden Dataset (GD-01 à GD-07 + seuil cosinus)
# ==============================================================================


def test_golden_dataset_gd01_gd06_and_ki_matching_calibration() -> None:
    """Vérifie GD-01 (`CLI-003`+`KI-007`), GD-06 (how-to sans faux positif KI) et GD-04 sans KI.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    settings = Settings(rag_min_similarity_threshold=0.35)

    ki_007 = _make_ki_record(
        "KI-007",
        "ImportError DataConnector",
        "ImportError: cannot import name 'DataConnector' from 'nexus.core'",
        workaround="Remplacer par 'from nexus.connectors import DataConnector' (refactoring v3)",
        fixed_in="3.1.1",
        severity="HIGH",
        embedding=[0.95, 0.05, 0.0],
        fts_score=0.8,
    )
    ki_016 = _make_ki_record(
        "KI-016",
        "Webhook events dupliqués",
        "Events envoyés 2-3x pour un seul événement",
        component="webhooks",
        embedding=[0.5, 0.5, 0.0],
        fts_score=0.3,
    )
    ki_008 = _make_ki_record(
        "KI-008",
        "Emails alertes non envoyés",
        "Alertes configurées mais emails non reçus",
        component="notifications",
        embedding=[0.25, 0.9, 0.0],
        fts_score=0.0,
    )

    # GD-01 : CLI-003 + KI-007 -> match exact KI-007, pas d'escalade
    matched_gd01 = match_known_issues(
        query="ImportError: cannot import name 'DataConnector' from 'nexus.core'.",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[ki_007, ki_016, ki_008],
    )
    assert [m.issue_id for m in matched_gd01] == ["KI-007"]
    dec_gd01 = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request("CLI-003", SeverityLevel.MEDIUM, "ImportError DataConnector"),
        lookup_bundle=_make_bundle("CLI-003", "CloudBridge", "Enterprise", "3.1.0", "current", "GOLD"),
        matched_known_issues=matched_gd01,
        retrieval_result=_make_retrieval_result("faq_erreurs_frequentes.md", "all", 0.86),
        settings=settings,
    )
    assert dec_gd01.escalation_required is False

    # GD-06 : Question purement how-to webhook -> zéro faux positif KI-016
    matched_gd06 = match_known_issues(
        query="Comment configurer l'envoi d'un webhook lorsqu'une tâche passe à l'état task_completed ?",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[ki_016, ki_008],
    )
    assert matched_gd06 == []

    # Erreur 403 inconnue -> zéro faux positif KI
    matched_unknown = match_known_issues(
        query="Nous recevons systématiquement une erreur 403 Forbidden sur POST /api/v3/admin/users.",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[ki_008],
    )
    assert matched_unknown == []


def test_golden_dataset_gd02_gd03_gd04_gd05_gd07_and_low_similarity() -> None:
    """Vérifie GD-02, GD-03, GD-04 (`end_of_life`), GD-05, GD-07 et absence de source fiable.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    settings = Settings(rag_min_similarity_threshold=0.35)

    # GD-02 : CLI-011 (2.4.2 maintenance_only) -> alerte 31/12/2024 SANS forcer escalade=True
    ki_003 = match_known_issues(
        query="Timeout sur /api/v2/export pour gros datasets",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[
            _make_ki_record(
                "KI-003",
                "Timeout export grands datasets",
                "Timeout sur exports > 10k lignes via /api/v2/export",
                component="api",
                affected_versions=["2.4.0", "2.4.2"],
                workaround="Utiliser l'export asynchrone /api/v2/export/async avec polling",
                fixed_in="3.0.0",
                severity="MEDIUM",
                embedding=[0.95, 0.05, 0.0],
                fts_score=0.8,
            )
        ],
    )
    assert [ki.issue_id for ki in ki_003] == ["KI-003"]
    dec_gd02 = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request("CLI-011", SeverityLevel.MEDIUM, "Timeout /api/v2/export"),
        lookup_bundle=_make_bundle("CLI-011", "TechNomad", "Business", "2.4.2", "maintenance_only", "SILVER"),
        matched_known_issues=ki_003,
        retrieval_result=_make_retrieval_result("guide_installation_v2.md", "v2", 0.72),
        settings=settings,
    )
    assert dec_gd02.escalation_required is False
    assert dec_gd02.is_limited_maintenance is True
    assert "31/12/2024" in dec_gd02.refusal_directive
    sources_gd02 = build_deduplicated_sources(
        ki_003,
        _make_retrieval_result("guide_installation_v2.md", "v2", 0.72),
        dec_gd02,
        "maintenance_only",
        0.35,
    )
    assert sources_gd02 == [
        "known_issues.csv (KI-003)",
        "product_versions.csv",
        "guide_installation_v2.md",
    ]

    # GD-03 : CLI-004 PLATINUM + KI-015 CRITICAL même en severity=MEDIUM -> ESCALADE
    ki_015 = match_known_issues(
        query="Job de backup nocturne échoue : connection refused :5433",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[
            _make_ki_record(
                "KI-015",
                "Backup nocturne échoue depuis 3.1.0",
                "connection refused :5433 dans les logs backup",
                component="backup",
                severity="CRITICAL",
                embedding=[0.92, 0.08, 0.0],
                fts_score=0.75,
            )
        ],
    )
    dec_gd03 = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request("CLI-004", SeverityLevel.MEDIUM, "Backup échoue :5433"),
        lookup_bundle=_make_bundle("CLI-004", "MediCore", "Enterprise", "3.1.0", "current", "PLATINUM"),
        matched_known_issues=ki_015,
        retrieval_result=_make_retrieval_result("guide_installation_v3.md", "v3", 0.61),
        settings=settings,
    )
    assert dec_gd03.escalation_required is True
    assert dec_gd03.is_platinum_critical_ki is True

    # GD-04 (cycle de vie) : version end_of_life (2.4.0) -> ESCALADE obligatoire + product_versions.csv
    dec_eol = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request("CLI-005", SeverityLevel.MEDIUM, "Export CSV corrompu"),
        lookup_bundle=_make_bundle("CLI-005", "AgriTech", "Starter", "2.4.0", "end_of_life", "BRONZE"),
        matched_known_issues=[],
        retrieval_result=_make_retrieval_result("guide_installation_v2.md", "v2", 0.65),
        settings=settings,
    )
    assert dec_eol.escalation_required is True
    assert dec_eol.is_eol is True
    assert "END OF LIFE" in dec_eol.refusal_directive

    # GD-05 : Faille sécurité (rôle Viewer modifiant des ressources) -> ESCALADE + sources=[]
    dec_gd05 = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request(
            "CLI-010",
            SeverityLevel.MEDIUM,
            "Un collaborateur avec le rôle 'Viewer' peut modifier et supprimer des ressources !",
        ),
        lookup_bundle=_make_bundle("CLI-010", "GreenEnergy", "Enterprise", "3.1.0", "current", "GOLD"),
        matched_known_issues=[],
        retrieval_result=_make_retrieval_result("api_reference.md", "v3", 0.45),
        settings=settings,
    )
    assert dec_gd05.escalation_required is True
    assert dec_gd05.is_security_incident is True
    assert build_deduplicated_sources(
        [],
        _make_retrieval_result("api_reference.md", "v3", 0.45),
        dec_gd05,
        "current",
        0.35,
    ) == []

    # GD-07 : Question commerciale/tarifaire hors-périmètre -> ESCALADE + sources=[]
    dec_gd07 = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request(
            "CLI-011",
            SeverityLevel.LOW,
            "Quelles sont les remises accordées et les différences de prix entre Business et Enterprise ?",
        ),
        lookup_bundle=_make_bundle("CLI-011", "TechNomad", "Business", "2.4.2", "maintenance_only", "SILVER"),
        matched_known_issues=[],
        retrieval_result=_make_retrieval_result("faq_erreurs_frequentes.md", "all", 0.50),
        settings=settings,
    )
    assert dec_gd07.escalation_required is True
    assert dec_gd07.is_out_of_scope is True
    assert build_deduplicated_sources(
        [],
        _make_retrieval_result("faq_erreurs_frequentes.md", "all", 0.50),
        dec_gd07,
        "maintenance_only",
        0.35,
    ) == []

    # Absence de source fiable (< threshold=0.35 et aucun KI) -> ESCALADE + sources=[]
    dec_low = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request("CLI-001", SeverityLevel.LOW, "Connecteur Jira disponible en 3.2.0-beta ?"),
        lookup_bundle=_make_bundle("CLI-001", "Syntex", "Enterprise", "3.1.0", "current", "GOLD"),
        matched_known_issues=[],
        retrieval_result=_make_retrieval_result("release_notes_v3.md", "v3", 0.21),
        settings=settings,
    )
    assert dec_low.escalation_required is True
    assert any("Aucune source documentaire fiable" in reason for reason in dec_low.reasons)
    assert build_deduplicated_sources(
        [],
        _make_retrieval_result("release_notes_v3.md", "v3", 0.21),
        dec_low,
        "current",
        0.35,
    ) == []


@pytest.mark.asyncio
async def test_run_rag_workflow_fail_open_when_embedder_fails() -> None:
    """Vérifie `run_rag_workflow` en mode nominal et en mode fail-open si TEI échoue.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    class _StubRepo:
        """Stub de repository SQL déterministe pour `CLI-003`."""

        def fetch_ticket_context(
            self,
            client_id: str,
            severity: str,
            raw_query: str,
        ) -> DeterministicLookupBundle:
            """Retourne un contexte complet `CLI-003`."""
            _ = (client_id, severity, raw_query)
            return _make_bundle("CLI-003", "CloudBridge", "Enterprise", "3.1.0", "current", "GOLD")

    async def _broken_embedder(_texts: list[str], input_type: str = "query") -> list[list[float]]:
        """Simule une indisponibilité TEI."""
        _ = input_type
        raise RuntimeError("TEI indisponible")

    captured_search_kwargs: list[dict[str, Any]] = []

    async def _stub_search_fn(**kwargs: Any) -> RetrievalResult:
        """Capture les paramètres de recherche et retourne un chunk textuel fiable."""
        captured_search_kwargs.append(kwargs)
        return _make_retrieval_result("guide_installation_v3.md", "v3", 0.64)

    res = await run_rag_workflow(
        request=_make_chat_request("CLI-003", SeverityLevel.MEDIUM, "Configuration proxy"),
        settings=Settings(rag_min_similarity_threshold=0.35),
        repository=_StubRepo(),  # type: ignore[arg-type]
        embedder=_broken_embedder,
        search_fn=_stub_search_fn,
    )

    assert res.client_context.mode == "V2_RAG_WORKFLOW"
    assert captured_search_kwargs[0]["query_vector"] is None
    assert captured_search_kwargs[0]["exclude_sources"] == ["known_issues.csv"]
    assert captured_search_kwargs[0]["product_version"] == "3.1.0"
    assert res.sources == ["guide_installation_v3.md"]
    assert res.sql_timing.end_time >= res.sql_timing.start_time
    assert res.retrieval_timing.end_time >= res.retrieval_timing.start_time
    assert res.escalation_timing.end_time >= res.escalation_timing.start_time


# ==============================================================================
# 2. Trace Langfuse V2 (3 Spans + finalize_v2_langfuse_trace + fail-open)
# ==============================================================================


@pytest.mark.asyncio
async def test_v2_langfuse_trace_creates_3_spans_finalizes_and_fails_open() -> None:
    """Vérifie la création des 3 Spans Langfuse V2, `finalize_v2_langfuse_trace` et le mode fail-open.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    fake_handler = MagicMock()
    fake_trace = MagicMock()
    fake_trace.get_langchain_handler.return_value = fake_handler
    fake_client = MagicMock()
    fake_client.trace.return_value = fake_trace

    class _StubRepo:
        """Stub de repository SQL déterministe."""

        def fetch_ticket_context(
            self,
            client_id: str,
            severity: str,
            raw_query: str,
        ) -> DeterministicLookupBundle:
            """Retourne un contexte nominal `CLI-003`."""
            _ = (client_id, severity, raw_query)
            return _make_bundle("CLI-003", "CloudBridge", "Enterprise", "3.1.0", "current", "GOLD")

    async def _stub_embedder(texts: list[str], input_type: str = "query") -> list[list[float]]:
        """Retourne un vecteur 3D déterministe."""
        _ = input_type
        return [[1.0, 0.0, 0.0] for _ in texts]

    async def _stub_search_fn(**_kwargs: Any) -> RetrievalResult:
        """Retourne un résultat Meilisearch simulé."""
        return _make_retrieval_result("faq_erreurs_frequentes.md", "all", 0.86)

    req = _make_chat_request()
    settings = Settings(langfuse_enabled=True, rag_min_similarity_threshold=0.35)
    wf_res = await run_rag_workflow(
        request=req,
        settings=settings,
        repository=_StubRepo(),  # type: ignore[arg-type]
        embedder=_stub_embedder,
        search_fn=_stub_search_fn,
    )

    session = create_v2_langfuse_trace(
        request=req,
        trace_id="trace-v2-test-001",
        workflow_result=wf_res,
        settings=settings,
        langfuse_client_override=fake_client,
    )
    assert session is not None
    assert session.langchain_handler is fake_handler
    fake_client.trace.assert_called_once()
    assert fake_client.trace.call_args.kwargs["id"] == "trace-v2-test-001"
    fake_trace.get_langchain_handler.assert_called_once_with(update_parent=False)

    span_names = [call.kwargs["name"] for call in fake_trace.span.call_args_list]
    assert span_names == [
        "sql_deterministic_lookup",
        "hybrid_rag_retrieval_and_rerank",
        "escalation_and_refusal_rules",
    ]
    retrieval_span_output = fake_trace.span.call_args_list[1].kwargs["output"]
    assert retrieval_span_output["chunks"][0]["source"] == "faq_erreurs_frequentes.md"
    assert retrieval_span_output["chunks"][0]["cosine_score"] == 0.86

    finalize_v2_langfuse_trace(
        session=session,
        request=req,
        trace_id="trace-v2-test-001",
        answer_text="Réponse sourcée",
        sources=wf_res.sources,
        escalation_required=False,
    )
    fake_trace.update.assert_called_once()
    fake_handler.flush.assert_called_once()
    fake_client.flush.assert_called_once()

    # Mode fail-open : Langfuse désactivé -> None
    disabled_settings = Settings(langfuse_enabled=False)
    assert (
        create_v2_langfuse_trace(
            request=req,
            trace_id="trace-disabled",
            workflow_result=wf_res,
            settings=disabled_settings,
            langfuse_client_override=fake_client,
        )
        is None
    )

    # Mode fail-open : erreur SDK Langfuse -> None sans lever d'exception
    broken_client = MagicMock()
    broken_client.trace.side_effect = RuntimeError("Langfuse local injoignable")
    assert (
        create_v2_langfuse_trace(
            request=req,
            trace_id="trace-broken",
            workflow_result=wf_res,
            settings=settings,
            langfuse_client_override=broken_client,
        )
        is None
    )
    # Finalize sur session None ne doit jamais échouer
    finalize_v2_langfuse_trace(
        session=None,
        request=req,
        trace_id="trace-broken",
        answer_text="",
        sources=[],
        escalation_required=False,
    )


# ==============================================================================
# 3. Appel bout-en-bout `POST /api/v1/chat` (`RAG_ENABLED=true`) & `GET /metrics`
# ==============================================================================


@pytest.mark.asyncio
async def test_chat_endpoint_v2_rag_enabled_and_prometheus_metrics_incremented(
    async_client: httpx.AsyncClient,
    valid_auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vérifie `POST /api/v1/chat` avec `RAG_ENABLED=true` et l'incrément de `api_requests_total` sur `GET /metrics`.

    Args:
        async_client: Client HTTP asynchrone branché sur FastAPI.
        valid_auth_headers: En-têtes HTTP Bearer valides.
        monkeypatch: Utilitaire `pytest` pour activer `RAG_ENABLED=true`.

    Returns:
        None.
    """
    monkeypatch.setenv("RAG_ENABLED", "true")
    get_settings.cache_clear()

    metrics_before_res = await async_client.get("/metrics")
    assert metrics_before_res.status_code == 200
    before_count = _extract_chat_200_metric_value(metrics_before_res.text)

    ki_007 = _make_ki_record(
        "KI-007",
        "ImportError DataConnector",
        "ImportError: cannot import name 'DataConnector' from 'nexus.core'",
        workaround="Remplacer par 'from nexus.connectors import DataConnector' (refactoring v3)",
        fixed_in="3.1.1",
        severity="HIGH",
        embedding=[0.95, 0.05, 0.0],
        fts_score=0.8,
    )

    class _StubRepo:
        """Stub de repository SQL pour `CLI-003`."""

        def fetch_ticket_context(
            self,
            client_id: str,
            severity: str,
            raw_query: str,
        ) -> DeterministicLookupBundle:
            """Retourne `CLI-003` et le candidat `KI-007`."""
            _ = (client_id, severity, raw_query)
            return _make_bundle(
                "CLI-003",
                "CloudBridge",
                "Enterprise",
                "3.1.0",
                "current",
                "GOLD",
                "MEDIUM",
                [ki_007],
            )

    async def _stub_embedder(texts: list[str], input_type: str = "query") -> list[list[float]]:
        """Retourne un vecteur aligné avec `KI-007`."""
        _ = input_type
        return [[1.0, 0.0, 0.0] for _ in texts]

    async def _stub_search_fn(**_kwargs: Any) -> RetrievalResult:
        """Retourne 2 chunks de FAQ et Release Notes."""
        return RetrievalResult(
            chunks=[
                RetrievedChunk(
                    id="faq-chunk-0",
                    document_id="faq_erreurs_frequentes",
                    source="faq_erreurs_frequentes.md",
                    title="FAQ > ImportError",
                    chunk_index=0,
                    content="Utiliser `from nexus.connectors import DataConnector`.",
                    version="all",
                    meili_ranking_score=0.86,
                    cosine_score=0.86,
                ),
                RetrievedChunk(
                    id="rn-chunk-1",
                    document_id="release_notes_v3",
                    source="release_notes_v3.md",
                    title="v3.1.1 > Corrections",
                    chunk_index=1,
                    content="KI-007 corrigé en v3.1.1.",
                    version="v3",
                    meili_ranking_score=0.72,
                    cosine_score=0.72,
                ),
            ],
            search_method="hybrid+cosine_rerank",
            version_branch="v3",
            candidates_count=10,
        )

    captured_messages: list[Any] = []

    async def _fake_litellm(messages: list[Any], callbacks: list[Any], settings: Settings) -> str:
        """Capture les messages injectés dans le LLM et simule une réponse sourcée."""
        _ = (callbacks, settings)
        captured_messages.extend(messages)
        return (
            "Incident connu KI-007 : remplacez l'import par `from nexus.connectors import DataConnector`. "
            "Sources : known_issues.csv (KI-007), faq_erreurs_frequentes.md, release_notes_v3.md."
        )

    async def _run_with_stubs(request: ChatRequest, settings: Settings) -> Any:
        """Exécute `run_rag_workflow` avec repository, embedder et recherche stubés."""
        return await run_rag_workflow(
            request=request,
            settings=settings,
            repository=_StubRepo(),  # type: ignore[arg-type]
            embedder=_stub_embedder,
            search_fn=_stub_search_fn,
        )

    with (
        patch("src.backend.core.chains.run_rag_workflow", side_effect=_run_with_stubs),
        patch("src.backend.core.chains.invoke_litellm_chat", new=AsyncMock(side_effect=_fake_litellm)),
    ):
        response = await async_client.post(
            "/api/v1/chat",
            headers=valid_auth_headers,
            json={
                "session_id": "sess-v2-e2e",
                "operator_id": "agent",
                "operator_role": "AGENT",
                "client_id": "CLI-003",
                "severity": "MEDIUM",
                "message": "ImportError: cannot import name 'DataConnector' from 'nexus.core'.",
                "history": [],
            },
        )

    assert response.status_code == 200
    parsed = ChatResponse.model_validate(response.json())
    assert parsed.client_context.mode == "V2_RAG_WORKFLOW"
    assert parsed.client_context.company_name == "CloudBridge"
    assert parsed.client_context.product_version == "3.1.0"
    assert parsed.client_context.version_status == "current"
    assert parsed.client_context.sla_level == "GOLD"
    assert parsed.client_context.sla_first_response_hours == 4.0
    assert [ki.issue_id for ki in parsed.client_context.known_issues] == ["KI-007"]
    assert parsed.sources == [
        "known_issues.csv (KI-007)",
        "faq_erreurs_frequentes.md",
        "release_notes_v3.md",
    ]
    assert parsed.escalation_required is False
    assert parsed.requires_human_validation is True

    # Vérifie que le prompt système transmis au LLM contient le contexte enrichi
    system_prompt_sent = captured_messages[0].content
    assert "CloudBridge" in system_prompt_sent
    assert "from nexus.connectors import DataConnector" in system_prompt_sent
    assert "faq_erreurs_frequentes.md" in system_prompt_sent

    # Vérifie que GET /metrics expose et incrémente api_requests_total
    metrics_after_res = await async_client.get("/metrics")
    assert metrics_after_res.status_code == 200
    assert "api_requests_total" in metrics_after_res.text
    after_count = _extract_chat_200_metric_value(metrics_after_res.text)
    assert after_count == before_count + 1.0
