"""Tests unitaires et fonctionnels du workflow RAGOps V2 (Étapes A à E).

Vérifie hors-ligne :
1. La calibration du matching `known_issues` (positifs `GD-01..GD-10` et zéro faux
   positif sur `GD-06` / `EVAL-002`, `GD-04` / `EVAL-006`, `GD-05`, `GD-07`).
2. Toutes les règles déterministes d'escalade et de refus (`CRITICAL`, `PLATINUM + KI-015`,
   `GOLD + KI-011` nominal, sécurité `Viewer` / `QI-01`..`QI-04`, `end_of_life` vs
   `maintenance_only`, hors périmètre `GD-07` et score cosinus < seuil).
3. La trace Langfuse V2 unifiée (3 Spans + `trace.get_langchain_handler()` + fail-open).
4. L'orchestration complète de `POST /api/v1/chat` lorsque `RAG_ENABLED=true`.
"""

from datetime import date, datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.backend.core.config import Settings, get_settings
from src.backend.core.schemas import (
    ChatRequest,
    ChatResponse,
    OperatorRole,
    SeverityLevel,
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
from src.backend.rag.reranker import RetrievedChunk
from src.backend.rag.retriever import RetrievalResult
from src.backend.rag.workflow import (
    build_deduplicated_sources,
    evaluate_v2_escalation_and_refusal,
    match_known_issues,
    run_rag_workflow,
)


def _make_chat_request(
    client_id: str = "CLI-003",
    severity: SeverityLevel = SeverityLevel.MEDIUM,
    message: str = "ImportError: cannot import name 'DataConnector' from 'nexus.core'.",
) -> ChatRequest:
    """Construit un objet `ChatRequest` valide pour les tests unitaires V2.

    Args:
        client_id: Identifiant client cible (`CLI-001`..`CLI-015`).
        severity: Niveau de criticité du ticket.
        message: Description du problème ou question support.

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
    """Construit un `KnownIssueRecord` de test.

    Args:
        issue_id: Code de l'incident (`KI-xxx`).
        title: Intitulé de l'incident.
        symptoms: Description des symptômes.
        component: Composant logiciel impacté.
        workaround: Solution de contournement.
        fixed_in: Version contenant le correctif.
        severity: Sévérité répertoriée.
        affected_versions: Versions affectées.
        embedding: Vecteur 3D ou 384D simulé.
        fts_score: Score lexical simulé.

    Returns:
        Un enregistrement `KnownIssueRecord`.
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
    """Construit un `DeterministicLookupBundle` simulé complet.

    Args:
        client_id: Identifiant du client.
        company_name: Raison sociale.
        contract_type: Type de contrat commercial.
        product_version: Version déployée.
        version_status: Statut cycle de vie (`current`, `maintenance_only`, `end_of_life`).
        sla_tier: Niveau SLA (`PLATINUM`, `GOLD`, `SILVER`, `BRONZE`).
        severity: Sévérité ticket.
        ki_list: Liste des incidents connus candidats.

    Returns:
        Un `DeterministicLookupBundle` prêt pour les tests.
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
    source_file: str = "faq_erreurs_frequentes.md",
    product_version: str = "all",
    cosine_score: float = 0.85,
    cache_hit: bool = False,
) -> RetrievalResult:
    """Construit un `RetrievalResult` contenant un chunk simulé.

    Args:
        source_file: Fichier source du chunk.
        product_version: Branche du chunk (`v2`, `v3`, `all`).
        cosine_score: Score cosinus simulé.
        cache_hit: Indicateur de hit cache Redis.

    Returns:
        Un objet `RetrievalResult`.
    """
    return RetrievalResult(
        chunks=[
            RetrievedChunk(
                id=1,
                document_id=source_file.replace(".md", ""),
                source_file=source_file,
                product_version=product_version,
                title="Section Test",
                chunk_index=0,
                content=f"[{source_file} | Section Test]\nContenu vérifié pour {product_version}.",
                rrf_score=0.032,
                cosine_score=cosine_score,
                vector_score=cosine_score,
                fts_score=0.6,
                vector_rank=1,
                fts_rank=1,
                embedding=None,
            )
        ],
        cache_hit=cache_hit,
        search_method="hybrid_rrf+cosine_rerank",
        version_branch="v2" if product_version == "v2" else "v3",
        corpus_version=2,
        candidates_count=5,
    )


# ==============================================================================
# 1. Tests de Calibration du Matching `known_issues`
# ==============================================================================


def test_known_issue_matching_precision_and_no_false_positives() -> None:
    """Vérifie le matching exact et l'absence totale de faux positifs sur GD-04/05/06/07.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    ki_007 = _make_ki_record(
        "KI-007",
        "ImportError DataConnector",
        "ImportError: cannot import name 'DataConnector' from 'nexus.core'",
        embedding=[0.95, 0.05, 0.0],
        fts_score=0.8,
    )
    ki_016 = _make_ki_record(
        "KI-016",
        "Webhook events dupliqués",
        "Events webhook envoyés 2-3x pour un seul événement",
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
    ki_009 = _make_ki_record(
        "KI-009",
        "Dashboard blanc après login",
        "TypeError: undefined is not a function en console JS",
        component="frontend",
        embedding=[0.33, 0.9, 0.0],
        fts_score=0.1,
    )
    ki_002 = _make_ki_record(
        "KI-002",
        "Incompatibilité Python 3.12",
        "AttributeError sur asyncio.coroutine deprecated",
        component="sdk",
        affected_versions=["2.3.5", "2.4.0", "2.4.2"],
        embedding=[0.37, 0.9, 0.0],
        fts_score=0.2,
    )

    # GD-01 -> doit matcher KI-007 uniquement
    matched_gd01 = match_known_issues(
        query="ImportError: cannot import name 'DataConnector' from 'nexus.core'.",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[ki_007, ki_016, ki_008],
    )
    assert [m.issue_id for m in matched_gd01] == ["KI-007"]

    # GD-06 / EVAL-002 (question purement how-to webhook) -> AUCUN faux positif KI-016 !
    matched_gd06 = match_known_issues(
        query="Comment configurer l'envoi d'un webhook lorsqu'une tâche passe à l'état task_completed ?",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[ki_016, ki_008],
    )
    assert matched_gd06 == []

    # GD-04 / EVAL-006 (403 admin inconnu) -> AUCUN faux positif (fts=0, overlap=0, cos<0.6)
    matched_gd04 = match_known_issues(
        query="Nous recevons systématiquement une erreur 403 Forbidden sur POST /api/v3/admin/users.",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[ki_008],
    )
    assert matched_gd04 == []

    # EVAL-005 (Page blanche après login) -> matche KI-009 grâce au recouvrement + FTS
    matched_eval05 = match_known_issues(
        query="Page blanche après login sur Chrome, pas d'erreur dans les logs serveur",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[ki_009, ki_008],
    )
    assert [m.issue_id for m in matched_eval05] == ["KI-009"]

    # EVAL-008 (Quelles versions Python supportées avec le SDK ?) -> matche KI-002
    matched_eval08 = match_known_issues(
        query="Quelles versions de Python sont supportées avec le SDK ?",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[ki_002],
    )
    assert [m.issue_id for m in matched_eval08] == ["KI-002"]


# ==============================================================================
# 2. Tests des Règles Déterministes d'Escalade, Refus et Cycle de Vie
# ==============================================================================


def test_escalation_rules_platinum_ki015_vs_gold_ki011_and_lifecycle() -> None:
    """Vérifie PLATINUM+KI-015, GOLD+KI-011 nominal, EOL vs maintenance_only et sécurité/hors-périmètre.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    settings = Settings(rag_min_similarity_threshold=0.35)

    # 1. GD-03 : CLI-004 PLATINUM + KI-015 CRITICAL même avec severity=MEDIUM -> ESCALADE
    ki_015 = match_known_issues(
        query="backup nocturne connection refused :5433",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[
            _make_ki_record(
                "KI-015",
                "Backup nocturne échoue depuis 3.1.0",
                "connection refused :5433 dans les logs backup",
                component="backup",
                severity="CRITICAL",
                embedding=[0.9, 0.1, 0.0],
                fts_score=0.7,
            )
        ],
    )
    dec_gd03 = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request("CLI-004", SeverityLevel.MEDIUM, "Backup échoue :5433"),
        lookup_bundle=_make_bundle("CLI-004", "MediCore", "Enterprise", "3.1.0", "current", "PLATINUM"),
        matched_known_issues=ki_015,
        retrieval_result=_make_retrieval_result("guide_installation_v3.md", "v3", 0.55),
        settings=settings,
    )
    assert dec_gd03.escalation_required is True
    assert dec_gd03.is_platinum_critical_ki is True

    # 2. GD-10 : CLI-008 GOLD + KI-011 CRITICAL en severity=HIGH -> NOMINAL (False)
    ki_011 = match_known_issues(
        query="AlembicError relation projects_v2 does not exist",
        query_embedding=[1.0, 0.0, 0.0],
        candidates=[
            _make_ki_record(
                "KI-011",
                "Migration v2->v3 échoue",
                "AlembicError: relation 'projects_v2' does not exist",
                component="migration",
                severity="CRITICAL",
                embedding=[0.95, 0.05, 0.0],
                fts_score=0.9,
            )
        ],
    )
    dec_gd10 = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request("CLI-008", SeverityLevel.HIGH, "AlembicError projects_v2"),
        lookup_bundle=_make_bundle("CLI-008", "FluxRetail", "Enterprise", "3.0.0", "supported", "GOLD"),
        matched_known_issues=ki_011,
        retrieval_result=_make_retrieval_result("faq_erreurs_frequentes.md", "all", 0.80),
        settings=settings,
    )
    assert dec_gd10.escalation_required is False
    assert dec_gd10.is_platinum_critical_ki is False

    # 3. Version end_of_life (2.3.5 / 2.4.0) -> ESCALADE obligatoire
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

    # 4. Version maintenance_only (2.4.2, GD-02/GD-09) -> avertissement SANS forcer escalation=True
    dec_maint = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request("CLI-011", SeverityLevel.MEDIUM, "Timeout /api/v2/export"),
        lookup_bundle=_make_bundle("CLI-011", "TechNomad", "Business", "2.4.2", "maintenance_only", "SILVER"),
        matched_known_issues=ki_011,
        retrieval_result=_make_retrieval_result("guide_installation_v2.md", "v2", 0.66),
        settings=settings,
    )
    assert dec_maint.escalation_required is False
    assert dec_maint.is_limited_maintenance is True
    assert "31/12/2024" in dec_maint.refusal_directive

    # 5. GD-05 (Sécurité Viewer même en MEDIUM) -> ESCALADE + sources=[]
    dec_sec = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request(
            "CLI-010",
            SeverityLevel.MEDIUM,
            "Un collaborateur avec le rôle 'Viewer' peut modifier et supprimer des ressources !",
        ),
        lookup_bundle=_make_bundle("CLI-010", "GreenEnergy", "Enterprise", "3.1.0", "current", "GOLD"),
        matched_known_issues=[],
        retrieval_result=_make_retrieval_result("api_reference.md", "v3", 0.31),
        settings=settings,
    )
    assert dec_sec.escalation_required is True
    assert dec_sec.is_security_incident is True
    assert build_deduplicated_sources([], _make_retrieval_result("api_reference.md", "v3", 0.31), dec_sec, "current", 0.35) == []

    # 6. GD-07 (Tarifs hors périmètre) -> ESCALADE + sources=[]
    dec_oos = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request(
            "CLI-011",
            SeverityLevel.LOW,
            "Quelles sont les remises accordées et les différences de prix entre l'abonnement Business et Enterprise ?",
        ),
        lookup_bundle=_make_bundle("CLI-011", "TechNomad", "Business", "2.4.2", "maintenance_only", "SILVER"),
        matched_known_issues=[],
        retrieval_result=_make_retrieval_result("faq_erreurs_frequentes.md", "all", 0.16),
        settings=settings,
    )
    assert dec_oos.escalation_required is True
    assert dec_oos.is_out_of_scope is True
    assert build_deduplicated_sources([], _make_retrieval_result("faq_erreurs_frequentes.md", "all", 0.16), dec_oos, "maintenance_only", 0.35) == []

    # 7. Absence de source fiable (score cosinus < 0.35 et aucun KI) -> ESCALADE
    dec_low = evaluate_v2_escalation_and_refusal(
        request=_make_chat_request("CLI-001", SeverityLevel.LOW, "Connecteur Jira disponible en 3.2.0-beta ?"),
        lookup_bundle=_make_bundle("CLI-001", "Syntex", "Enterprise", "3.1.0", "current", "GOLD"),
        matched_known_issues=[],
        retrieval_result=_make_retrieval_result("release_notes_v3.md", "v3", 0.21),
        settings=settings,
    )
    assert dec_low.escalation_required is True
    assert any("Aucune source documentaire fiable" in reason for reason in dec_low.reasons)


# ==============================================================================
# 3. Tests de la Trace Langfuse Unifiée (3 Spans + CallbackHandler + Fail-Open)
# ==============================================================================


def test_v2_langfuse_trace_creates_3_spans_and_unified_handler() -> None:
    """Vérifie que `create_v2_langfuse_trace` crée 1 trace, 3 Spans et le handler LangChain.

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
            """Retourne un contexte nominal CLI-003."""
            _ = (client_id, severity, raw_query)
            return _make_bundle("CLI-003", "CloudBridge", "Enterprise", "3.1.0", "current", "GOLD")

    class _StubEmbedder:
        """Stub d'embeddings 3D."""

        def embed_texts(self, texts: list[str]) -> Any:
            """Retourne un faux résultat d'embeddings."""
            return MagicMock(embeddings=[[1.0, 0.0, 0.0] for _ in texts])

    class _StubRetriever:
        """Stub de recherche hybride."""

        def search(self, **_kwargs: Any) -> RetrievalResult:
            """Retourne un résultat hybride simulé."""
            return _make_retrieval_result("faq_erreurs_frequentes.md", "all", 0.86, cache_hit=True)

    req = _make_chat_request()
    settings = Settings(langfuse_enabled=True, rag_min_similarity_threshold=0.35)
    wf_res = run_rag_workflow(
        request=req,
        settings=settings,
        repository=_StubRepo(),  # type: ignore[arg-type]
        retriever=_StubRetriever(),  # type: ignore[arg-type]
        embeddings_client=_StubEmbedder(),  # type: ignore[arg-type]
    )

    session = create_v2_langfuse_trace(
        request=req,
        trace_id="trace-test-1234",
        workflow_result=wf_res,
        settings=settings,
        langfuse_client_override=fake_client,
    )
    assert session is not None
    assert session.langchain_handler is fake_handler
    fake_client.trace.assert_called_once()
    assert fake_client.trace.call_args.kwargs["id"] == "trace-test-1234"

    span_names = [call.kwargs["name"] for call in fake_trace.span.call_args_list]
    assert span_names == [
        "sql_deterministic_lookup",
        "hybrid_rag_retrieval_and_rerank",
        "escalation_and_refusal_rules",
    ]
    retrieval_span_output = fake_trace.span.call_args_list[1].kwargs["output"]
    assert retrieval_span_output["cache_hit"] is True
    assert retrieval_span_output["chunks"][0]["cosine_score"] == 0.86

    finalize_v2_langfuse_trace(
        session=session,
        request=req,
        trace_id="trace-test-1234",
        answer_text="Réponse sourcée",
        sources=wf_res.sources,
        escalation_required=False,
    )
    fake_trace.update.assert_called_once()
    fake_handler.flush.assert_called_once()
    fake_client.flush.assert_called_once()

    # Vérification mode fail-open si Langfuse lève une erreur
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


# ==============================================================================
# 4. Test Intégration FastAPI `POST /api/v1/chat` en Mode V2 (`RAG_ENABLED=true`)
# ==============================================================================


@pytest.mark.asyncio
async def test_chat_endpoint_v2_rag_workflow_populates_sources_and_context(
    async_client: httpx.AsyncClient,
    valid_auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vérifie le flux complet `POST /api/v1/chat` en mode `RAG_ENABLED=true`.

    Args:
        async_client: Client HTTP asynchrone branché sur FastAPI.
        valid_auth_headers: En-têtes HTTP Bearer valides.
        monkeypatch: Utilitaire `pytest` pour activer `RAG_ENABLED`.

    Returns:
        None.
    """
    monkeypatch.setenv("RAG_ENABLED", "true")
    get_settings.cache_clear()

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

    class _StubEmbedder:
        """Stub d'embeddings 3D."""

        def embed_texts(self, texts: list[str]) -> Any:
            """Retourne un vecteur aligné avec `KI-007`."""
            return MagicMock(embeddings=[[1.0, 0.0, 0.0] for _ in texts])

    class _StubRetriever:
        """Stub de recherche hybride retournant 2 sources distinctes."""

        def search(self, **_kwargs: Any) -> RetrievalResult:
            """Retourne des chunks de FAQ et Release Notes."""
            return RetrievalResult(
                chunks=[
                    RetrievedChunk(
                        id=1,
                        document_id="faq_erreurs_frequentes",
                        source_file="faq_erreurs_frequentes.md",
                        product_version="all",
                        title="FAQ > ImportError",
                        chunk_index=0,
                        content="Utiliser `from nexus.connectors import DataConnector`.",
                        rrf_score=0.032,
                        cosine_score=0.86,
                    ),
                    RetrievedChunk(
                        id=2,
                        document_id="release_notes_v3",
                        source_file="release_notes_v3.md",
                        product_version="v3",
                        title="v3.1.1 > Corrections",
                        chunk_index=1,
                        content="KI-007 corrigé en v3.1.1.",
                        rrf_score=0.029,
                        cosine_score=0.72,
                    ),
                ],
                cache_hit=False,
                version_branch="v3",
                corpus_version=2,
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

    def _run_with_stubs(request: ChatRequest, settings: Settings) -> Any:
        """Exécute le vrai `run_rag_workflow` avec repository/retriever stubés."""
        return run_rag_workflow(
            request=request,
            settings=settings,
            repository=_StubRepo(),  # type: ignore[arg-type]
            retriever=_StubRetriever(),  # type: ignore[arg-type]
            embeddings_client=_StubEmbedder(),  # type: ignore[arg-type]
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

    # Vérification du contenu exact du SystemMessage injecté dans le LLM
    system_prompt_sent = captured_messages[0].content
    assert "CloudBridge" in system_prompt_sent
    assert "from nexus.connectors import DataConnector" in system_prompt_sent
    assert "faq_erreurs_frequentes.md" in system_prompt_sent
