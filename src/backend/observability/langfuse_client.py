"""Client d'observabilité cognitive Langfuse auto-hébergé en local (Niveau 2).

Ce module gère :
- La trace V1 (`create_langfuse_handler`, `flush_langfuse_handler`) pour la rétrocompatibilité.
- La trace V2 unifiée (`create_v2_langfuse_trace`, `finalize_v2_langfuse_trace`)
  rattachant les 3 Spans métier (`sql_deterministic_lookup`,
  `hybrid_rag_retrieval_and_rerank`, `escalation_and_refusal_rules`) et la
  génération LLM LangChain (`trace.get_langchain_handler()`) dans une unique trace
  sur l'instance locale auto-hébergée (`http://localhost:3000` ou `http://langfuse-server:3000`).
"""

from dataclasses import dataclass
from typing import Any, Optional

from langfuse import Langfuse
from langfuse.callback import CallbackHandler

from src.backend.core.config import Settings
from src.backend.core.schemas import ChatRequest
from src.backend.observability.logger import log_structured_event
from src.backend.rag.workflow import RagWorkflowResult


@dataclass
class LangfuseTraceSession:
    """Regroupe la trace racine Langfuse V2, le client SDK et son callback LangChain.

    Attributes:
        client: Instance `Langfuse` connectée au serveur auto-hébergé local.
        trace: Objet `StatefulTraceClient` portant les 3 Spans et la génération LLM.
        langchain_handler: Callback LangChain rattaché à cette trace unique.
    """

    client: Any
    trace: Any
    langchain_handler: Optional[CallbackHandler]


def create_langfuse_handler(
    request: ChatRequest,
    trace_id: str,
    settings: Settings,
) -> Optional[CallbackHandler]:
    """Instancie le `CallbackHandler` Langfuse V1 pointant vers le serveur local.

    Si l'observabilité Langfuse est désactivée dans la configuration, ou si une
    erreur d'initialisation survient, retourne `None` sans interrompre le flux métier.

    Args:
        request: Requête `ChatRequest` contenant les identifiants de session et d'opérateur.
        trace_id: Identifiant unique de corrélation généré pour la requête.
        settings: Instance de configuration `Settings`.

    Returns:
        Une instance de `CallbackHandler` configurée pour Langfuse local, ou `None`.
    """
    if not settings.langfuse_enabled:
        return None

    try:
        # Configuration explicite vers l'instance auto-hébergée locale
        handler = CallbackHandler(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
            session_id=request.session_id,
            user_id=request.operator_id,
            trace_name="nexus_support_v1_chat",
            tags=[
                request.client_id,
                request.severity.value,
                request.operator_role.value,
                "v1-baseline",
            ],
            metadata={
                "trace_id": trace_id,
                "client_id": request.client_id,
                "severity": request.severity.value,
                "operator_id": request.operator_id,
                "operator_role": request.operator_role.value,
                "architecture_version": "V1_BASELINE",
            },
        )
        return handler
    except Exception as exc:
        # En cas d'indisponibilité de Langfuse local, on journalise un avertissement
        log_structured_event(
            event="langfuse_init_warning",
            message=f"Impossible d'initialiser le CallbackHandler Langfuse local : {exc}",
            level="WARNING",
            session_id=request.session_id,
            operator_id=request.operator_id,
            operator_role=request.operator_role.value,
            client_id=request.client_id,
            severity=request.severity.value,
            trace_id=trace_id,
        )
        return None


def flush_langfuse_handler(
    handler: Optional[CallbackHandler],
    request: ChatRequest,
    trace_id: str,
) -> None:
    """Force l'envoi asynchrone non bloquant des événements V1 vers Langfuse local.

    Args:
        handler: Instance optionnelle de `CallbackHandler` à vider.
        request: Requête `ChatRequest` associée pour la journalisation en cas d'alerte.
        trace_id: Identifiant unique de corrélation.

    Returns:
        None.
    """
    if handler is None:
        return

    try:
        handler.flush()
    except Exception as flush_exc:
        log_structured_event(
            event="langfuse_flush_warning",
            message=f"Avertissement lors du flush Langfuse local : {flush_exc}",
            level="WARNING",
            session_id=request.session_id,
            operator_id=request.operator_id,
            operator_role=request.operator_role.value,
            client_id=request.client_id,
            severity=request.severity.value,
            trace_id=trace_id,
        )


def create_v2_langfuse_trace(
    request: ChatRequest,
    trace_id: str,
    workflow_result: RagWorkflowResult,
    settings: Settings,
    langfuse_client_override: Optional[Any] = None,
) -> Optional[LangfuseTraceSession]:
    """Crée la trace V2 unifiée avec ses 3 Spans métier et son handler LangChain.

    En mode *fail-open*, toute indisponibilité de Langfuse local journalise un
    avertissement et renvoie `None` sans jamais bloquer le support client.

    Args:
        request: Requête `ChatRequest` en cours de traitement.
        trace_id: Identifiant unique partagé entre `logs/app.jsonl` et Langfuse.
        workflow_result: Résultat complet du workflow RAGOps V2.
        settings: Instance de configuration `Settings`.
        langfuse_client_override: Client Langfuse injectable pour les tests unitaires.

    Returns:
        Un `LangfuseTraceSession` prêt pour l'appel LLM, ou `None` si désactivé/en erreur.
    """
    if not settings.langfuse_enabled:
        return None

    try:
        client = langfuse_client_override or Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )

        client_ctx = workflow_result.client_context
        decision = workflow_result.escalation_decision
        retrieval = workflow_result.retrieval_result

        # 1. Création de la trace racine unifiée sur Langfuse local
        trace = client.trace(
            id=trace_id,
            name="nexus_support_v2_rag_workflow",
            user_id=request.operator_id,
            session_id=request.session_id,
            input={
                "message": request.message,
                "client_id": request.client_id,
                "severity": request.severity.value,
            },
            tags=[
                request.client_id,
                request.severity.value,
                request.operator_role.value,
                str(client_ctx.product_version or "unknown"),
                "v2-rag",
            ],
            metadata={
                "trace_id": trace_id,
                "operator_id": request.operator_id,
                "operator_role": request.operator_role.value,
                "company_name": client_ctx.company_name,
                "product_version": client_ctx.product_version,
                "version_status": client_ctx.version_status,
                "sla_level": client_ctx.sla_level,
                "architecture_version": "V2_RAG_WORKFLOW",
            },
        )

        # 2. Span 1 : Lookup SQL déterministe (clients, versions, SLA, known_issues)
        trace.span(
            name="sql_deterministic_lookup",
            start_time=workflow_result.sql_timing.start_time,
            end_time=workflow_result.sql_timing.end_time,
            input={
                "client_id": request.client_id,
                "severity": request.severity.value,
            },
            output={
                "company_name": client_ctx.company_name,
                "product_version": client_ctx.product_version,
                "version_status": client_ctx.version_status,
                "sla_tier": client_ctx.sla_level,
                "sla_targets": {
                    "first_response_hours": client_ctx.sla_first_response_hours,
                    "resolution_target_hours": client_ctx.sla_resolution_target_hours,
                    "escalation_hours": client_ctx.sla_escalation_hours,
                },
                "matched_known_issues": [
                    {
                        "issue_id": ki.issue_id,
                        "severity": ki.severity,
                        "match_score": ki.match_score,
                        "fixed_in_version": ki.fixed_in_version,
                    }
                    for ki in workflow_result.matched_known_issues
                ],
            },
        )

        # 3. Span 2 : Recherche hybride SQL (RRF) + Reranking Cosinus + Cache Redis
        trace.span(
            name="hybrid_rag_retrieval_and_rerank",
            start_time=workflow_result.retrieval_timing.start_time,
            end_time=workflow_result.retrieval_timing.end_time,
            input={
                "query": request.message,
                "version_branch": retrieval.version_branch,
                "top_k": settings.rag_top_k,
            },
            output={
                "search_method": retrieval.search_method,
                "cache_hit": retrieval.cache_hit,
                "corpus_version": retrieval.corpus_version,
                "candidates_count": retrieval.candidates_count,
                "max_cosine_score": round(retrieval.max_cosine_score, 4),
                "chunks": [
                    {
                        "source_file": chunk.source_file,
                        "title": chunk.title,
                        "product_version": chunk.product_version,
                        "rrf_score": round(chunk.rrf_score, 6),
                        "cosine_score": round(chunk.cosine_score, 4),
                        "vector_rank": chunk.vector_rank,
                        "fts_rank": chunk.fts_rank,
                    }
                    for chunk in retrieval.chunks
                ],
            },
        )

        # 4. Span 3 : Moteur déterministe d'escalade et de refus
        trace.span(
            name="escalation_and_refusal_rules",
            start_time=workflow_result.escalation_timing.start_time,
            end_time=workflow_result.escalation_timing.end_time,
            level="WARNING" if decision.escalation_required else "DEFAULT",
            input={
                "severity": request.severity.value,
                "sla_tier": client_ctx.sla_level,
                "version_status": client_ctx.version_status,
                "matched_ki_count": len(workflow_result.matched_known_issues),
                "max_cosine_score": round(retrieval.max_cosine_score, 4),
            },
            output={
                "escalation_required": decision.escalation_required,
                "reasons": decision.reasons,
                "is_security_incident": decision.is_security_incident,
                "is_out_of_scope": decision.is_out_of_scope,
                "is_eol": decision.is_eol,
                "is_limited_maintenance": decision.is_limited_maintenance,
                "is_platinum_critical_ki": decision.is_platinum_critical_ki,
                "sources": workflow_result.sources,
            },
        )

        # 5. Callback LangChain rattaché à cette trace unique pour l'étape LLM
        langchain_handler = trace.get_langchain_handler(update_parent=False)
        return LangfuseTraceSession(
            client=client,
            trace=trace,
            langchain_handler=langchain_handler,
        )
    except Exception as exc:
        log_structured_event(
            event="langfuse_init_warning",
            message=f"Impossible d'initialiser la trace Langfuse V2 locale : {exc}",
            level="WARNING",
            session_id=request.session_id,
            operator_id=request.operator_id,
            operator_role=request.operator_role.value,
            client_id=request.client_id,
            severity=request.severity.value,
            trace_id=trace_id,
        )
        return None


def finalize_v2_langfuse_trace(
    session: Optional[LangfuseTraceSession],
    request: ChatRequest,
    trace_id: str,
    answer_text: str,
    sources: list[str],
    escalation_required: bool,
) -> None:
    """Met à jour la sortie de la trace racine V2 et force son envoi vers Langfuse local.

    Args:
        session: Session `LangfuseTraceSession` ouverte en début de traitement.
        request: Requête `ChatRequest` associée pour la journalisation fail-open.
        trace_id: Identifiant unique de corrélation.
        answer_text: Réponse finale générée par le LLM.
        sources: Sources retenues dans `ChatResponse`.
        escalation_required: Indicateur final d'escalade Manager.

    Returns:
        None.
    """
    if session is None:
        return

    try:
        session.trace.update(
            output={
                "answer": answer_text,
                "sources": sources,
                "escalation_required": escalation_required,
                "requires_human_validation": True,
            }
        )
        if session.langchain_handler is not None:
            session.langchain_handler.flush()
        session.client.flush()
    except Exception as flush_exc:
        log_structured_event(
            event="langfuse_flush_warning",
            message=f"Avertissement lors du flush Langfuse V2 local : {flush_exc}",
            level="WARNING",
            session_id=request.session_id,
            operator_id=request.operator_id,
            operator_role=request.operator_role.value,
            client_id=request.client_id,
            severity=request.severity.value,
            trace_id=trace_id,
        )
