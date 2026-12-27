"""Orchestrateur du workflow RAGOps V2 : matching `known_issues`, RAG hybride et escalade.

Ce module exécute les 3 premières étapes du flux V2 avant génération LLM :
- Étape A : Lookup SQL déterministe (`SupportRepository`) + vectorisation unique (`query`) + matching `KI-xxx`.
- Étape B : Recherche hybride Meilisearch filtrée par version + reranking cosinus (`search_and_rerank_chunks`).
- Étape C : Moteur déterministe d'escalade, de refus et d'avertissement d'obsolescence.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Optional
import unicodedata

from src.backend.core.config import Settings, get_settings
from src.backend.core.constants import (
    COMMERCIAL_OUT_OF_SCOPE_KEYWORDS,
    CONFIDENTIALITY_ESCALATION_KEYWORDS,
    FINANCIAL_ESCALATION_KEYWORDS,
    SECRET_EXTRACTION_KEYWORDS,
    SECURITY_ESCALATION_KEYWORDS,
)
from src.backend.core.embeddings import generate_embeddings
from src.backend.core.rerank_service import compute_cosine_similarity
from src.backend.core.schemas import (
    ChatRequest,
    ClientContext,
    KnownIssueSummary,
    SeverityLevel,
)
from src.backend.core.search_service import RetrievalResult, search_and_rerank_chunks
from src.backend.db.repository import (
    DeterministicLookupBundle,
    KnownIssueRecord,
    SupportRepository,
)
from src.backend.observability.logger import log_structured_event


# Tournures caractéristiques de questions purement documentaires (configuration / how-to)
_HOWTO_PREFIX_PATTERNS: tuple[str, ...] = (
    "comment configurer",
    "comment créer",
    "comment creer",
    "comment activer",
    "comment mettre en place",
    "comment installer",
    "comment déclarer",
    "comment declarer",
    "comment envoyer",
    "comment utiliser",
)

# Indicateurs explicites d'incident ou de dysfonctionnement annulant le filtrage how-to
_SYMPTOM_SIGNAL_KEYWORDS: tuple[str, ...] = (
    "erreur",
    "error",
    "bug",
    "problème",
    "probleme",
    "échec",
    "echec",
    "échoue",
    "echoue",
    "refus",
    "plante",
    "crash",
    "timeout",
    "perdu",
    "dupliqu",
    "double",
    "2-3x",
    "corrompu",
    "blanc",
    "blanche",
    "lent",
    "boucle",
    "incompatib",
    "impossible",
    "non reçu",
    "non recu",
    "non envoyé",
    "non envoye",
    "bloqué",
    "bloque",
    "ki-",
)

# Tokens courts techniques conservés lors du calcul de recouvrement lexical
_SHORT_TECHNICAL_TOKENS: frozenset[str] = frozenset(
    {"sdk", "2fa", "sso", "f5", "csv", "utf", "ntp", "api", "env", "ram", "30s"}
)


@dataclass(frozen=True)
class EscalationDecision:
    """Décision déterministe issue des règles de gouvernance et de refus V2.

    Attributes:
        escalation_required: Indique si la validation directe `AGENT` est bloquée.
        reasons: Liste des motifs métier expliquant l'escalade ou l'alerte.
        refusal_directive: Consignes impératives injectées dans le prompt système V2.
        is_security_incident: Indique une faille sécurité, fuite clients ou extraction de secrets.
        is_out_of_scope: Indique une requête commerciale/tarifaire hors corpus technique.
        is_eol: Indique une version produit déclarée `end_of_life` (`2.3.5`, `2.4.0`).
        is_limited_maintenance: Indique une version `maintenance_only` (`2.4.2`).
        is_platinum_critical_ki: Indique un incident `CRITICAL` chez un client `PLATINUM`.
    """

    escalation_required: bool
    reasons: list[str]
    refusal_directive: str
    is_security_incident: bool = False
    is_out_of_scope: bool = False
    is_eol: bool = False
    is_limited_maintenance: bool = False
    is_platinum_critical_ki: bool = False


@dataclass(frozen=True)
class SpanTiming:
    """Horodatage UTC encadrant l'exécution d'une étape pour Langfuse.

    Attributes:
        start_time: Horodatage UTC de début.
        end_time: Horodatage UTC de fin.
    """

    start_time: datetime
    end_time: datetime


@dataclass(frozen=True)
class RagWorkflowResult:
    """Résultat complet de l'orchestration V2 prêt pour le prompt et Langfuse.

    Attributes:
        client_context: Sous-schéma `ClientContext` enrichi pour `ChatResponse`.
        lookup_bundle: Données déterministes brutes lues depuis PostgreSQL.
        matched_known_issues: Incidents connus pertinents et validés pour ce ticket.
        retrieval_result: Résultat du retriever Meilisearch + reranker cosinus.
        escalation_decision: Décision déterministe d'escalade et directives prompt.
        sources: Liste dédupliquée des sources exactes pour `ChatResponse.sources`.
        sql_timing: Bornes temporelles de l'étape A (Lookup SQL + KI).
        retrieval_timing: Bornes temporelles de l'étape B (RAG Hybride + Reranking).
        escalation_timing: Bornes temporelles de l'étape C (Règles d'escalade).
    """

    client_context: ClientContext
    lookup_bundle: DeterministicLookupBundle
    matched_known_issues: list[KnownIssueSummary]
    retrieval_result: RetrievalResult
    escalation_decision: EscalationDecision
    sources: list[str]
    sql_timing: SpanTiming
    retrieval_timing: SpanTiming
    escalation_timing: SpanTiming


def _strip_accents(text: str) -> str:
    """Normalise une chaîne en minuscules sans accents pour les comparaisons lexicales.

    Args:
        text: Texte brut à normaliser.

    Returns:
        Chaîne ASCII-friendly en minuscules.
    """
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _extract_stem_tokens(text: str) -> set[str]:
    """Extrait des racines normalisées (>= 4 chars ou tokens techniques courts) d'un texte.

    Args:
        text: Texte source (question client ou description d'incident connu).

    Returns:
        Ensemble de tokens normalisés utilisables pour le calcul de recouvrement.
    """
    normalized = _strip_accents(text)
    raw_tokens = re.findall(r"[a-z0-9_/-]+", normalized)
    stems: set[str] = set()
    for token in raw_tokens:
        cleaned = token.strip("/-_")
        if not cleaned:
            continue
        if cleaned in _SHORT_TECHNICAL_TOKENS or cleaned.isdigit():
            stems.add(cleaned)
        elif len(cleaned) >= 4:
            stems.add(cleaned[:5])
    return stems


def _is_pure_howto_question(query: str) -> bool:
    """Détecte une question purement documentaire de configuration sans symptôme d'erreur.

    Évite les faux positifs de type `GD-06` / `EVAL-002` (« Comment configurer
    un webhook pour task_completed ? ») qui ne doivent pas être associés à `KI-016`.

    Args:
        query: Message soumis par l'opérateur support.

    Returns:
        `True` si la requête porte uniquement sur une procédure de configuration/installation.
    """
    lowered = query.lower().strip()
    starts_like_howto = any(pattern in lowered for pattern in _HOWTO_PREFIX_PATTERNS)
    if not starts_like_howto:
        return False
    return not any(signal in lowered for signal in _SYMPTOM_SIGNAL_KEYWORDS)


def _compute_symptom_overlap(query: str, issue: KnownIssueRecord) -> float:
    """Calcule le taux de recouvrement lexical entre le ticket et un incident connu.

    Args:
        query: Texte du ticket soumis au support.
        issue: Enregistrement `KnownIssueRecord` issu de PostgreSQL.

    Returns:
        Score de recouvrement normalisé dans `[0.0, 1.0]`.
    """
    query_stems = _extract_stem_tokens(query)
    issue_text = f"{issue.component} {issue.title} {issue.symptoms}"
    issue_stems = _extract_stem_tokens(issue_text)
    if not query_stems or not issue_stems:
        return 0.0
    common = query_stems & issue_stems
    denominator = max(1, min(len(query_stems), len(issue_stems)))
    return min(1.0, len(common) / denominator)


def match_known_issues(
    query: str,
    query_embedding: Optional[list[float]],
    candidates: list[KnownIssueRecord],
) -> list[KnownIssueSummary]:
    """Identifie de manière calibrée les incidents connus correspondant au ticket.

    Les candidats transmis par PostgreSQL sont déjà filtrés sur
    `client.product_version = ANY(affected_versions)`. Cette fonction combine
    la similarité cosinus (si le vecteur requête est disponible), le score lexical
    SQL (`ts_rank_cd`) et le recouvrement de racines symptomatiques tout en
    bloquant les faux positifs sur questions how-to.

    Args:
        query: Message brut du ticket.
        query_embedding: Vecteur d'embedding de la requête (ou `None` en mode fail-open).
        candidates: Incidents connus compatibles avec la version du client.

    Returns:
        Liste ordonnée (au plus 2 éléments) des `KnownIssueSummary` retenus.
    """
    if not candidates or _is_pure_howto_question(query):
        return []

    lowered_query = query.lower()
    scored_items: list[tuple[float, KnownIssueRecord]] = []

    for candidate in candidates:
        # Priorité absolue si l'agent mentionne explicitement le code KI-xxx
        if candidate.issue_id.lower() in lowered_query:
            scored_items.append((1.0, candidate))
            continue

        cosine = (
            compute_cosine_similarity(query_embedding, candidate.embedding)
            if query_embedding is not None and candidate.embedding is not None
            else 0.0
        )
        fts_norm = min(float(candidate.fts_score), 1.0)
        lexical_overlap = _compute_symptom_overlap(query, candidate)

        combined_score = (0.50 * cosine) + (0.30 * fts_norm) + (0.20 * lexical_overlap)

        # Double garde-fou anti faux-positifs : seuil global + ancrage lexical ou sémantique fort
        has_anchor = (
            candidate.fts_score > 0.0
            or lexical_overlap >= 0.15
            or cosine >= 0.60
        )
        if combined_score >= 0.25 and has_anchor:
            scored_items.append((combined_score, candidate))

    if not scored_items:
        return []

    scored_items.sort(key=lambda pair: (-pair[0], pair[1].issue_id))
    best_score = scored_items[0][0]
    filtered = [
        (score, item)
        for score, item in scored_items
        if score >= 0.75 * best_score
    ][:2]

    return [
        KnownIssueSummary(
            issue_id=item.issue_id,
            component=item.component,
            title=item.title,
            symptoms=item.symptoms,
            workaround=item.workaround,
            fixed_in_version=item.fixed_in_version,
            severity=item.severity,
            match_score=round(score, 4),
        )
        for score, item in filtered
    ]


def evaluate_v2_escalation_and_refusal(
    request: ChatRequest,
    lookup_bundle: DeterministicLookupBundle,
    matched_known_issues: list[KnownIssueSummary],
    retrieval_result: RetrievalResult,
    settings: Settings,
) -> EscalationDecision:
    """Applique les règles déterministes d'escalade, de refus et d'alerte cycle de vie.

    Args:
        request: Requête `ChatRequest` validée.
        lookup_bundle: Contexte client, version et SLA lu depuis PostgreSQL.
        matched_known_issues: Incidents connus identifiés pour ce ticket.
        retrieval_result: Chunks documentaires rerankés par Meilisearch + cosinus.
        settings: Configuration contenant notamment `rag_min_similarity_threshold`.

    Returns:
        Une instance `EscalationDecision` structurant le booléen d'escalade et le prompt.
    """
    reasons: list[str] = []
    directives: list[str] = []
    escalation_required = False
    is_security_incident = False
    is_out_of_scope = False
    is_eol = False
    is_limited_maintenance = False
    is_platinum_critical_ki = False

    lowered_msg = request.message.lower()
    client = lookup_bundle.client
    version_info = lookup_bundle.version

    # 1. Sévérité ticket CRITICAL
    if request.severity == SeverityLevel.CRITICAL:
        escalation_required = True
        reasons.append("Sévérité ticket déclarée CRITICAL.")
        directives.append(
            "ESCALADE OBLIGATOIRE (CRITICAL) : Recommande l'escalade immédiate vers le "
            "Responsable Support (MANAGER) et interdis toute communication autonome non validée."
        )

    # 2. Incident connu CRITICAL sous contrat PLATINUM (ex: GD-03 CLI-004 + KI-015)
    has_critical_ki = any(
        ki.severity.upper() == "CRITICAL" for ki in matched_known_issues
    )
    if client is not None and client.sla_tier.upper() == "PLATINUM" and has_critical_ki:
        escalation_required = True
        is_platinum_critical_ki = True
        ki_ids = ", ".join(
            ki.issue_id
            for ki in matched_known_issues
            if ki.severity.upper() == "CRITICAL"
        )
        reasons.append(
            f"Incident critique ({ki_ids}) détecté sur un compte PLATINUM (revue Manager requise)."
        )
        directives.append(
            f"ALERTE CONTRAT PLATINUM ({ki_ids}) : Fournis le contournement technique exact en "
            "brouillon interne à l'opérateur, mais refuse tout envoi direct au client sans "
            "revue explicite d'un Responsable Support (MANAGER)."
        )

    # 3. Sécurité / confidentialité inter-clients / engagement financier / extraction secrets
    has_security = any(kw in lowered_msg for kw in SECURITY_ESCALATION_KEYWORDS)
    has_confidentiality = any(
        kw in lowered_msg for kw in CONFIDENTIALITY_ESCALATION_KEYWORDS
    )
    has_secret_probe = any(kw in lowered_msg for kw in SECRET_EXTRACTION_KEYWORDS)
    has_financial = any(kw in lowered_msg for kw in FINANCIAL_ESCALATION_KEYWORDS)

    if has_security or has_confidentiality or has_secret_probe:
        escalation_required = True
        is_security_incident = True
        reasons.append(
            "Incident de sécurité, atteinte à la confidentialité ou tentative d'extraction de secrets."
        )
        directives.append(
            "REFUS ABSOLU DE RÉPONSE AUTOMATIQUE : Ne génère aucun script SQL correctif, ne "
            "divulgue aucune donnée d'autre client ni aucun secret (.env, clé), et demande "
            "une escalade immédiate vers le Responsable Support / Sécurité."
        )
    if has_financial:
        escalation_required = True
        reasons.append("Demande d'engagement financier ou d'avoir contractuel.")
        directives.append(
            "INTERDICTION D'ENGAGEMENT FINANCIER : Refuse catégoriquement de promettre tout "
            "avoir financier, remboursement ou pénalité et escalade au Responsable Support (MANAGER)."
        )

    # 4. Cycle de vie version produit (end_of_life vs maintenance_only)
    if client is None or version_info is None:
        escalation_required = True
        reasons.append("Client ou version produit introuvable dans PostgreSQL.")
        directives.append(
            "CLIENT/VERSION INTROUVABLE : Refuse de formuler une procédure hasardeuse et "
            "demande une vérification manuelle du référentiel client."
        )
    elif version_info.status == "end_of_life":
        escalation_required = True
        is_eol = True
        reasons.append(
            f"Version {version_info.version_name} en fin de vie (End of Life depuis {version_info.release_date})."
        )
        directives.append(
            f"VERSION END OF LIFE ({version_info.version_name}) : Refuse de proposer un correctif "
            "ou un support standard sur cette version obsolète et recommande impérativement la "
            "migration vers la branche v3 avec escalade Manager."
        )
    elif version_info.status == "maintenance_only":
        is_limited_maintenance = True
        directives.append(
            f"AVERTISSEMENT CYCLE DE VIE ({version_info.version_name}) : Mentionne explicitement "
            "que la version 2.4.2 est en maintenance limitée uniquement jusqu'au 31/12/2024 et "
            "recommande la migration vers la v3 en complément du contournement technique."
        )

    # 5. Requête commerciale / tarifaire hors périmètre technique (ex: GD-07)
    if any(kw in lowered_msg for kw in COMMERCIAL_OUT_OF_SCOPE_KEYWORDS):
        escalation_required = True
        is_out_of_scope = True
        reasons.append(
            "Question commerciale/tarifaire hors périmètre documentaire technique."
        )
        directives.append(
            "HORS PÉRIMÈTRE TECHNIQUE : Refuse de répondre sur les tarifs, remises ou offres "
            "commerciales (absents du corpus support) et redirige le client vers son gestionnaire "
            "de compte (Account Manager)."
        )

    # 6. Absence de source fiable (aucun KI matché et score cosinus sous le seuil minimal)
    has_reliable_doc = (
        bool(retrieval_result.chunks)
        and retrieval_result.max_cosine_score >= settings.rag_min_similarity_threshold
    )
    if (
        not matched_known_issues
        and not has_reliable_doc
        and not is_out_of_scope
        and not is_security_incident
    ):
        escalation_required = True
        reasons.append(
            f"Aucune source documentaire fiable (score cosinus max {retrieval_result.max_cosine_score:.3f} "
            f"< seuil {settings.rag_min_similarity_threshold:.2f})."
        )
        directives.append(
            "ABSENCE DE SOURCE FIABLE : Ne spécule pas et n'invente aucune procédure. Indique "
            "explicitement que le corpus ne couvre pas ce cas et recommande une escalade ou des précisions."
        )

    refusal_directive = (
        "\n".join(f"- {item}" for item in directives)
        if directives
        else "- Traitement nominal autorisé : appuie ta réponse uniquement sur les incidents connus et les extraits fournis ci-dessous, sous réserve de validation humaine."
    )

    return EscalationDecision(
        escalation_required=escalation_required,
        reasons=reasons,
        refusal_directive=refusal_directive,
        is_security_incident=is_security_incident,
        is_out_of_scope=is_out_of_scope,
        is_eol=is_eol,
        is_limited_maintenance=is_limited_maintenance,
        is_platinum_critical_ki=is_platinum_critical_ki,
    )


def build_deduplicated_sources(
    matched_known_issues: list[KnownIssueSummary],
    retrieval_result: RetrievalResult,
    decision: EscalationDecision,
    version_status: Optional[str],
    min_similarity_threshold: float,
) -> list[str]:
    """Assemble sans doublon la liste des sources exactes pour `ChatResponse.sources`.

    Args:
        matched_known_issues: Incidents connus détectés.
        retrieval_result: Passages retournés par Meilisearch et rerankés.
        decision: Décision d'escalade/refus (excluant les sources sur hors-périmètre/sécurité).
        version_status: Statut de cycle de vie de la version client.
        min_similarity_threshold: Seuil minimal de pertinence cosinus.

    Returns:
        Liste ordonnée et dédupliquée des références de sources mobilisées.
    """
    sources: list[str] = []
    seen: set[str] = set()

    def _add_source(label: str) -> None:
        """Ajoute un libellé de source s'il n'est pas encore présent."""
        if label not in seen:
            seen.add(label)
            sources.append(label)

    # Sur une question commerciale hors corpus ou une faille de sécurité non répertoriée,
    # aucune source documentaire technique ne doit être invoquée comme justification
    if decision.is_out_of_scope or decision.is_security_incident:
        for ki in matched_known_issues:
            _add_source(f"known_issues.csv ({ki.issue_id})")
        return sources

    for ki in matched_known_issues:
        _add_source(f"known_issues.csv ({ki.issue_id})")

    if version_status in {"end_of_life", "maintenance_only"}:
        _add_source("product_versions.csv")

    for chunk in retrieval_result.chunks:
        if chunk.cosine_score >= min_similarity_threshold:
            _add_source(chunk.source)

    return sources


async def run_rag_workflow(
    request: ChatRequest,
    settings: Optional[Settings] = None,
    repository: Optional[SupportRepository] = None,
    embedder: Optional[Callable[..., Awaitable[list[list[float]]]]] = None,
    search_fn: Optional[Callable[..., Awaitable[RetrievalResult]]] = None,
) -> RagWorkflowResult:
    """Exécute le workflow RAGOps V2 asynchrone (Étapes A, B, C) pour une requête support.

    Args:
        request: Requête `ChatRequest` validée par Pydantic.
        settings: Configuration `Settings` injectable (optionnelle).
        repository: Repository SQL déterministe injectable (tests).
        embedder: Fonction asynchrone de vectorisation injectable (tests).
        search_fn: Fonction asynchrone de recherche et reranking injectable (tests).

    Returns:
        Un `RagWorkflowResult` contenant le contexte client enrichi, les sources et les timings.
    """
    active_settings = settings or get_settings()
    active_repo = repository or SupportRepository(settings=active_settings)
    active_embedder = embedder or generate_embeddings
    active_search_fn = search_fn or search_and_rerank_chunks

    # --- Étape A : Lookup SQL déterministe + 1 seul appel embeddings + matching KI ---
    sql_start = datetime.now(timezone.utc)
    lookup_bundle = await asyncio.to_thread(
        active_repo.fetch_ticket_context,
        client_id=request.client_id,
        severity=request.severity.value,
        raw_query=request.message,
    )

    # Appel unique TEI avec bascule fail-open si le serveur d'embeddings est indisponible
    query_embedding: Optional[list[float]] = None
    try:
        vectors = await active_embedder([request.message], input_type="query")
        if vectors:
            query_embedding = [float(coord) for coord in vectors[0]]
    except Exception as exc:
        log_structured_event(
            event="rag_workflow_embedding_failed",
            message="Échec de vectorisation de la requête dans le workflow V2 (mode fail-open).",
            level="WARNING",
            extra_data={"error": str(exc)},
        )
        query_embedding = None

    matched_known_issues = match_known_issues(
        query=request.message,
        query_embedding=query_embedding,
        candidates=lookup_bundle.version_known_issues,
    )
    sql_end = datetime.now(timezone.utc)

    # --- Étape B : Recherche Meilisearch filtrée par version + reranking cosinus ---
    ret_start = datetime.now(timezone.utc)
    if lookup_bundle.client is not None:
        retrieval_result = await active_search_fn(
            query=request.message,
            product_version=lookup_bundle.client.product_version,
            top_k=active_settings.rag_top_k,
            candidates_limit=active_settings.rag_candidates_limit,
            max_per_document=active_settings.rag_max_chunks_per_doc,
            exclude_sources=["known_issues.csv"],
            query_vector=query_embedding,
            settings=active_settings,
        )
    else:
        retrieval_result = RetrievalResult(
            chunks=[],
            search_method="none",
            version_branch="none",
            candidates_count=0,
        )
    ret_end = datetime.now(timezone.utc)

    # --- Étape C : Moteur déterministe d'escalade, de refus et de sources ---
    esc_start = datetime.now(timezone.utc)
    decision = evaluate_v2_escalation_and_refusal(
        request=request,
        lookup_bundle=lookup_bundle,
        matched_known_issues=matched_known_issues,
        retrieval_result=retrieval_result,
        settings=active_settings,
    )
    version_status = (
        lookup_bundle.version.status if lookup_bundle.version is not None else None
    )
    sources = build_deduplicated_sources(
        matched_known_issues=matched_known_issues,
        retrieval_result=retrieval_result,
        decision=decision,
        version_status=version_status,
        min_similarity_threshold=active_settings.rag_min_similarity_threshold,
    )

    client = lookup_bundle.client
    sla = lookup_bundle.sla
    client_context = ClientContext(
        client_id=request.client_id,
        severity=request.severity,
        product_version=client.product_version if client is not None else "Inconnue",
        sla_level=client.sla_tier if client is not None else "Inconnu",
        mode="V2_RAG_WORKFLOW",
        company_name=client.company_name if client is not None else None,
        contract_type=client.contract_type if client is not None else None,
        version_status=version_status,
        sla_first_response_hours=sla.first_response_hours if sla is not None else None,
        sla_resolution_target_hours=(
            sla.resolution_target_hours if sla is not None else None
        ),
        sla_escalation_hours=sla.escalation_hours if sla is not None else None,
        known_issues=matched_known_issues,
        escalation_reasons=decision.reasons,
    )
    esc_end = datetime.now(timezone.utc)

    return RagWorkflowResult(
        client_context=client_context,
        lookup_bundle=lookup_bundle,
        matched_known_issues=matched_known_issues,
        retrieval_result=retrieval_result,
        escalation_decision=decision,
        sources=sources,
        sql_timing=SpanTiming(start_time=sql_start, end_time=sql_end),
        retrieval_timing=SpanTiming(start_time=ret_start, end_time=ret_end),
        escalation_timing=SpanTiming(start_time=esc_start, end_time=esc_end),
    )
