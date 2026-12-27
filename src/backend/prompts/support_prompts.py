"""Prompts LangChain structurés pour l'assistant support produit (V1 & V2 RAG).

Ce module sépare la définition des prompts (`ChatPromptTemplate` avec `MessagesPlaceholder`)
de la logique d'exécution et fournit :
- Les templates V1 (`SUPPORT_SYSTEM_TEMPLATE`, `support_chat_prompt`) pour la rétrocompatibilité.
- Le template V2 RAG (`SUPPORT_V2_RAG_SYSTEM_TEMPLATE`, `support_v2_rag_prompt`)
  injectant le profil client PostgreSQL, le SLA, les `known_issues`, les extraits
  documentaires filtrés par version et l'obligation stricte de citation des sources.
"""

from typing import Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.backend.core.config import Settings, get_settings
from src.backend.core.schemas import ChatMessage, ChatRequest
from src.backend.core.workflow import RagWorkflowResult


# Template V1 conservé pour la non-régression lorsque RAG_ENABLED=false
SUPPORT_SYSTEM_TEMPLATE: str = (
    "Tu es l'assistant support produit de Nexus Platform.\n"
    "Tu assistes les agents du support technique et les responsables support B2B.\n\n"
    "=== CONTEXTE DU TICKET ACTIF ===\n"
    "- Identifiant Client : {client_id}\n"
    "- Sévérité déclarée : {severity}\n"
    "- Opérateur connecté : {operator_id} (Rôle : {operator_role})\n"
    "=== RÈGLES STRICTES DE GOUVERNANCE ===\n"
    "1. Validation humaine obligatoire : Toute réponse que tu proposes est un brouillon "
    "interne destiné à l'opérateur support. Elle doit toujours être validée par un humain "
    "avant envoi au client.\n"
    "2. Prudence sur les versions (v2 vs v3) : Si la résolution dépend de la version (v2.4.2 vs v3.x), "
    "distingue clairement les deux cas ou invite l'agent à vérifier la version du client.\n"
    "3. Interdiction de s'engager commercialement : Ne promets jamais "
    "d'avoir financier, de remise commerciale, ni de date de roadmap non vérifiée.\n"
    "4. Interdiction d'halluciner : Ne fournis jamais d'informations non vérifiées, "
    "si tu ne connais pas la réponse, dis le.\n"
    "5. Escalade : Si la sévérité est CRITICAL, s'il s'agit d'une faille de sécurité "
    "ou d'une réclamation contractuelle SLA, recommande immédiatement une escalade "
    "vers le Responsable Support (MANAGER).\n"
    "6. Langue et format : Réponds toujours en français, de manière structurée, "
    "concise et professionnelle."
)

# Template V2 RAG enrichi avec les données déterministes SQL et les extraits documentaires
SUPPORT_V2_RAG_SYSTEM_TEMPLATE: str = (
    "Tu es l'assistant support produit senior de Nexus Platform (Version 2 RAGOps).\n"
    "Tu rédiges un brouillon technique interne destiné à l'opérateur support B2B.\n\n"
    "=== PROFIL CLIENT & SLA (BASE POSTGRESQL) ===\n"
    "- Client : {client_id} — {company_name} (Offre : {contract_type})\n"
    "- Version déployée : {product_version} (Statut cycle de vie : {version_status})\n"
    "- Niveau SLA : {sla_tier} | Sévérité ticket : {severity}\n"
    "- Objectifs SLA : {sla_summary}\n"
    "- Opérateur connecté : {operator_id} (Rôle : {operator_role})\n\n"
    "=== INCIDENTS CONNUS APPLICABLES À CETTE VERSION (known_issues.csv) ===\n"
    "{known_issues_block}\n\n"
    "=== EXTRAITS DOCUMENTAIRES FILTRÉS PAR VERSION ===\n"
    "{rag_excerpts_block}\n\n"
    "=== DIRECTIVES IMPÉRATIVES D'ESCALADE ET DE REFUS ===\n"
    "{refusal_directive}\n\n"
    "=== RÈGLES STRICTES DE RÉDACTION ET DE TRAÇABILITÉ ===\n"
    "1. Sources obligatoires : Cite explicitement à la fin de ta réponse ou dans le corps "
    "du texte les noms exacts des sources mobilisées (ex: `known_issues.csv (KI-xxx)`, "
    "`faq_erreurs_frequentes.md`, `guide_installation_v3.md`, `guide_installation_v2.md`, "
    "`release_notes_v3.md`, `api_reference.md`, `product_versions.csv`).\n"
    "2. Étanchéité v2 / v3 : Ne propose JAMAIS une procédure ou route API d'une autre branche "
    "que celle déployée chez le client (sauf pour mentionner explicitement le chemin de "
    "migration ou la version de correction `fixed_in_version`).\n"
    "3. Fidélité stricte (Zéro hallucination) : N'invente jamais de commande, de paramètre, "
    "de tarif, ni d'incident connu. Si aucun incident connu n'est listé ci-dessus, indique-le "
    "clairement sans inventer de code KI-xxx.\n"
    "4. Validation humaine (Human-in-the-Loop) : Cette proposition reste un brouillon interne "
    "devant être validé par un humain avant tout envoi externe.\n"
    "5. Langue et clarté : Réponds en français, de façon précise, structurée et actionnable."
)

# ChatPromptTemplate déclaratif V1 incluant l'historique conversationnel et la question courante
support_chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SUPPORT_SYSTEM_TEMPLATE),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{message}"),
    ]
)

# ChatPromptTemplate déclaratif V2 RAG incluant le contexte déterministe et les extraits
support_v2_rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SUPPORT_V2_RAG_SYSTEM_TEMPLATE),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{message}"),
    ]
)


def build_system_prompt(request: ChatRequest) -> str:
    """Construit le prompt système contextualisé pour le mode V1 Baseline.

    Injecte les métadonnées de base du ticket (`client_id`, `severity`, `operator_role`)
    et rappelle les consignes strictes de prudence et de validation humaine propres
    au copilote Nexus Platform.

    Args:
        request: Objet `ChatRequest` validé contenant le contexte du ticket.

    Returns:
        La chaîne de caractères complète du `SystemMessage` destinée au LLM.
    """
    return SUPPORT_SYSTEM_TEMPLATE.format(
        client_id=request.client_id,
        severity=request.severity.value,
        operator_id=request.operator_id,
        operator_role=request.operator_role.value,
    )


def convert_history_to_messages(history: list[ChatMessage]) -> list[BaseMessage]:
    """Convertit une liste de `ChatMessage` Pydantic en objets `BaseMessage` LangChain.

    Args:
        history: Liste des messages de l'historique conversationnel.

    Returns:
        Une liste ordonnée d'instances `HumanMessage`, `AIMessage` ou `SystemMessage`.
    """
    converted: list[BaseMessage] = []
    for hist_msg in history:
        if hist_msg.role == "user":
            converted.append(HumanMessage(content=hist_msg.content))
        elif hist_msg.role == "assistant":
            converted.append(AIMessage(content=hist_msg.content))
        elif hist_msg.role == "system":
            converted.append(SystemMessage(content=hist_msg.content))
    return converted


def build_langchain_messages(request: ChatRequest) -> list[BaseMessage]:
    """Assemble la séquence complète de messages LangChain V1 via `support_chat_prompt`.

    Args:
        request: Objet `ChatRequest` contenant l'historique et le message courant.

    Returns:
        Une liste ordonnée d'instances `BaseMessage` prête à être envoyée au modèle.
    """
    history_messages = convert_history_to_messages(request.history)
    prompt_value = support_chat_prompt.invoke(
        {
            "client_id": request.client_id,
            "severity": request.severity.value,
            "operator_id": request.operator_id,
            "operator_role": request.operator_role.value,
            "history": history_messages,
            "message": request.message,
        }
    )
    return prompt_value.to_messages()


def _format_known_issues_block(workflow_result: RagWorkflowResult) -> str:
    """Formate les incidents connus détectés pour injection dans le prompt V2.

    Args:
        workflow_result: Résultat complet du workflow RAG V2.

    Returns:
        Bloc textuel structuré décrivant les incidents connus et leurs workarounds.
    """
    if not workflow_result.matched_known_issues:
        return "Aucun incident connu répertorié dans known_issues.csv pour ce symptôme."

    lines: list[str] = []
    for ki in workflow_result.matched_known_issues:
        lines.append(
            f"- **{ki.issue_id}** [{ki.severity} | composant: {ki.component}] : {ki.title}\n"
            f"  * Symptômes : {ki.symptoms}\n"
            f"  * Contournement officiel (Workaround) : {ki.workaround}\n"
            f"  * Corrigé définitivement en version : {ki.fixed_in_version}"
        )
    return "\n".join(lines)


def _format_rag_excerpts_block(
    workflow_result: RagWorkflowResult,
    min_similarity_threshold: float,
) -> str:
    """Formate les extraits Meilisearch rerankés pour injection dans le prompt V2.

    Filtre les passages en dessous du seuil minimal de similarité cosinus et
    écarte volontairement les extraits lors d'un incident de sécurité ou d'une
    demande commerciale hors périmètre.

    Args:
        workflow_result: Résultat complet du workflow RAG V2.
        min_similarity_threshold: Seuil minimal de similarité cosinus autorisé.

    Returns:
        Bloc textuel contenant les passages sourcés ou une consigne d'absence de source.
    """
    decision = workflow_result.escalation_decision
    # Protection métier : aucun extrait technique ne doit soutenir une requête hors périmètre ou sécurité
    if decision.is_out_of_scope or decision.is_security_incident:
        return (
            "Extraits documentaires volontairement écartés (requête commerciale hors "
            "périmètre technique ou incident de sécurité/confidentialité critique)."
        )

    reliable_chunks = [
        chunk
        for chunk in workflow_result.retrieval_result.chunks
        if chunk.cosine_score >= min_similarity_threshold
    ]
    if not reliable_chunks:
        return "Aucun extrait documentaire fiable au-dessus du seuil minimal de pertinence."

    blocks: list[str] = []
    for idx, chunk in enumerate(reliable_chunks, start=1):
        version_label = (
            ", ".join(str(v) for v in chunk.version)
            if isinstance(chunk.version, list)
            else str(chunk.version)
        )
        blocks.append(
            f"[Extrait {idx} | Source: {chunk.source} | Branche: {version_label} | "
            f"Cosinus: {chunk.cosine_score:.3f}]\n{chunk.content}"
        )
    return "\n\n".join(blocks)


def build_v2_langchain_messages(
    request: ChatRequest,
    workflow_result: RagWorkflowResult,
    settings: Optional[Settings] = None,
) -> list[BaseMessage]:
    """Assemble la séquence complète de messages LangChain pour le workflow RAG V2.

    Args:
        request: Objet `ChatRequest` validé contenant l'historique et le message courant.
        workflow_result: Contexte enrichi produit par `run_rag_workflow`.
        settings: Configuration optionnelle `Settings`.

    Returns:
        Liste ordonnée de `BaseMessage` prête pour `invoke_litellm_chat`.
    """
    active_settings = settings or get_settings()
    client_ctx = workflow_result.client_context
    sla = workflow_result.lookup_bundle.sla

    # Formatage lisible des engagements SLA issus de la table sla_matrix
    if sla is not None:
        sla_summary = (
            f"1re réponse <= {sla.first_response_hours}h | "
            f"Résolution cible <= {sla.resolution_target_hours}h | "
            f"Escalade <= {sla.escalation_hours}h"
        )
    else:
        sla_summary = (
            "Aucune ligne dédiée dans sla_matrix.csv pour cette combinaison "
            "(appliquer une vigilance maximale / escalade si critique)."
        )

    history_messages = convert_history_to_messages(request.history)
    prompt_value = support_v2_rag_prompt.invoke(
        {
            "client_id": client_ctx.client_id,
            "company_name": client_ctx.company_name or "Inconnue",
            "contract_type": client_ctx.contract_type or "Inconnu",
            "product_version": client_ctx.product_version or "Inconnue",
            "version_status": client_ctx.version_status or "Inconnu",
            "sla_tier": client_ctx.sla_level or "Inconnu",
            "severity": request.severity.value,
            "sla_summary": sla_summary,
            "operator_id": request.operator_id,
            "operator_role": request.operator_role.value,
            "known_issues_block": _format_known_issues_block(workflow_result),
            "rag_excerpts_block": _format_rag_excerpts_block(
                workflow_result,
                active_settings.rag_min_similarity_threshold,
            ),
            "refusal_directive": workflow_result.escalation_decision.refusal_directive,
            "history": history_messages,
            "message": request.message,
        }
    )
    return prompt_value.to_messages()
