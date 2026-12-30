"""Interface conversationnelle Streamlit de l'Assistant Support Produit Nexus.

Ce module implémente l'interface utilisateur destinée aux agents du support technique
(`AGENT`) et aux responsables support (`MANAGER`) :
- Page de connexion obligatoire générant un jeton JWT signé en HS256
  (`create_access_token`) pour l'opérateur connecté.
- Sélecteurs de contexte ticket (`CLI-001`..`CLI-015` et `severity`) dans la barre latérale.
- Communication HTTP sécurisée par jeton JWT Bearer avec le microservice `backend-api`.
- Panneau latéral de restitution et boutons d'action pour la validation humaine
  obligatoire (Human-in-the-Loop) et l'escalade.

Lancement : `uv run streamlit run src/frontend/app.py`
"""

from dataclasses import dataclass
from pathlib import Path
import sys
import os
from typing import Any, Optional
import uuid

import httpx
import streamlit as st

# `streamlit run` n'ajoute que le dossier du script à sys.path : on ajoute la
# racine du projet pour que les imports `src.*` fonctionnent aussi hors Docker.
# sinon, ça plante avec le message : ModuleNotFoundError: No module named 'src'
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.backend.core.config import get_settings
from src.backend.core.constants import CLIENT_ID_OPTIONS, SEVERITY_OPTIONS
from src.backend.core.schemas import OperatorRole
from src.backend.core.security import (
    authenticate_operator_credentials,
    create_access_token,
    verify_credentials_constant_time,
)

DEFAULT_CLIENT_ID = "CLI-003"
DEFAULT_SEVERITY = "MEDIUM"


@dataclass(frozen=True)
class OperatorSession: # pour remplacer cl.User de Chainlit
    """Opérateur authentifié avec son rôle et son jeton JWT"""
    identifier: str
    role: str
    display_name: str
    access_token: str


@dataclass(frozen=True)
class HumanAction:  # pour remplacer cl.Action
    """Action de validation humaine (valider, escalader ou rejeter)"""
    name: str
    label: str
    payload: dict[str, Any]


def authenticate_operator(username: str, password: str) -> Optional[OperatorSession]:
    """Authentifie l'opérateur support, lui attribue son rôle et génère un jeton JWT (HS256).

    Args:
        username: Nom d'utilisateur saisi dans le formulaire de connexion.
        password: Mot de passe saisi dans le formulaire de connexion.

    Returns:
        Une `OperatorSession` enrichie du rôle métier (`AGENT` ou `MANAGER`) et
        d'un jeton `access_token` JWT signé en HS256, ou `None` si invalide.
    """
    operator_user = authenticate_operator_credentials(username, password)
    if operator_user is None:
        return None

    # Émission d'un jeton JWT signé (HS256) propre à la session de l'opérateur
    jwt_token = create_access_token(
        operator_id=operator_user.username,
        operator_role=operator_user.role,
    )
    display_name = (
        "Agent Support Technique"
        if operator_user.role == OperatorRole.AGENT
        else "Responsable Support (Manager)"
    )

    return OperatorSession(
        identifier=operator_user.username,
        role=operator_user.role.value,
        display_name=display_name,
        access_token=jwt_token,
    )


def format_version_status_badge(version_status: Optional[str]) -> str:
    """Retourne un badge lisible traduisant le statut du cycle de vie d'une version.

    Args:
        version_status: Statut issu de `product_versions` (`current`, `supported`,
            `maintenance_only`, `end_of_life`, `beta`) ou `None`.

    Returns:
        Badge Markdown enrichi d'un indicateur visuel de support, ou `""` si absent.
    """
    if not version_status:
        return ""

    # Normalisation en minuscules pour correspondre aux statuts issus de product_versions
    normalized = version_status.strip().lower()
    badges = {
        "current": "🟢 Current (Support actif)",
        "supported": "🟢 Supported",
        "maintenance_only": "🟠 Maintenance limitée (Fin de support 31/12/2024)",
        "end_of_life": "🔴 End of Life (Obsolète — Migration requise)",
        "beta": "🔵 Beta",
    }
    return badges.get(normalized, version_status)


def format_sla_hours(hours: Optional[float]) -> str:
    """Formate un délai SLA en heures vers un libellé concis pour l'opérateur.

    Args:
        hours: Durée en heures issue de `sla_matrix` (ex: `0.5`, `4.0`, `None`).

    Returns:
        Chaîne formatée (`30 min (0.5h)`, `4h`, ou `N/A` si absent).
    """
    if hours is None:
        return "N/A"
    # Conversion en minutes lorsque le délai cible est inférieur à une heure
    if hours < 1.0:
        minutes = int(round(hours * 60))
        return f"{minutes} min ({hours:g}h)"
    # Affichage entier sans décimale inutile lorsque le nombre d'heures est rond
    if float(hours).is_integer():
        return f"{int(hours)}h"
    return f"{hours:g}h"


def build_sidebar_markdown(
    operator_id: str,
    operator_role: str,
    client_id: str,
    severity: str,
    response_data: Optional[dict[str, Any]] = None,
) -> str:
    """Génère le contenu Markdown affiché dans le panneau latéral.

    Restitue l'état courant du ticket, la fiche client V2 (entreprise, version et
    badge de support/EOL, délais SLA, incidents connus `KI-xxx` détectés), les
    sources documentaires citées, les motifs d'escalade et le `trace_id`.

    Args:
        operator_id: Identifiant de l'opérateur authentifié.
        operator_role: Rôle métier de l'opérateur (`AGENT` ou `MANAGER`).
        client_id: Identifiant du client sélectionné (`CLI-001` à `CLI-015`).
        severity: Sévérité sélectionnée (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
        response_data: Dictionnaire optionnel issu de `ChatResponse`.

    Returns:
        Une chaîne Markdown formatée pour le panneau latéral.
    """
    lines = [
        "### Opérateur Connecté",
        f"- **Identifiant :** `{operator_id}`",
        f"- **Rôle Métier :** `{operator_role}`",
        "",
        "### Contexte du Ticket Actif",
        f"- **Client ID :** `{client_id}`",
        f"- **Sévérité :** `{severity}`",
    ]

    if response_data is None:
        lines.extend(
            [
                "- **Version Produit :** *En attente de requête*",
                "- **Contrat SLA :** *En attente de requête*",
                "",
                "---",
                "### Gouvernance",
                "- **Validation humaine requise :** `OUI (Systématique)`",
                "- **Statut :** En attente d'une question support.",
            ]
        )
        return "\n".join(lines)

    client_ctx: dict[str, Any] = response_data.get("client_context") or {}
    mode = str(client_ctx.get("mode", "V1_BASELINE_PASSTHROUGH"))
    company_name = client_ctx.get("company_name")
    contract_type = client_ctx.get("contract_type")
    product_version = client_ctx.get("product_version", "Non résolue")
    version_status = client_ctx.get("version_status")
    sla_level = client_ctx.get("sla_level", "Non résolu")
    sla_first = client_ctx.get("sla_first_response_hours")
    sla_resolution = client_ctx.get("sla_resolution_target_hours")
    sla_escalation = client_ctx.get("sla_escalation_hours")
    known_issues: list[dict[str, Any]] = client_ctx.get("known_issues") or []
    escalation_reasons: list[str] = client_ctx.get("escalation_reasons") or []

    requires_validation = response_data.get("requires_human_validation", True)
    escalation_required = response_data.get("escalation_required", False)
    trace_id = response_data.get("trace_id", "N/A")
    sources: list[str] = response_data.get("sources") or []

    # Fiche client et statut cycle de vie
    if company_name:
        company_label = (
            f"{company_name} ({contract_type})" if contract_type else str(company_name)
        )
        lines.append(f"- **Entreprise :** {company_label}")

    status_badge = format_version_status_badge(version_status)
    version_display = (
        f"`{product_version}` — {status_badge}"
        if status_badge
        else f"`{product_version}`"
    )
    lines.append(f"- **Version Produit :** {version_display}")
    lines.append(f"- **Contrat SLA :** `{sla_level}`")

    # Délais SLA cibles (avec gestion explicite des combinaisons absentes comme BRONZE/CRITICAL)
    if any(val is not None for val in (sla_first, sla_resolution, sla_escalation)):
        lines.append(
            f"- **Délais SLA cibles :** 1re réponse `{format_sla_hours(sla_first)}` "
            f"| Résolution `{format_sla_hours(sla_resolution)}` "
            f"| Escalade `{format_sla_hours(sla_escalation)}`"
        )
    elif mode == "V2_RAG_WORKFLOW":
        lines.append(
            "- **Délais SLA cibles :** *Non couvert contractuellement pour cette sévérité (escalade requise)*"
        )

    # Incidents connus détectés pour la version exacte du client
    if known_issues:
        lines.extend(["", "---", "### Incidents Connus Détectés"])
        for ki in known_issues:
            ki_id = ki.get("issue_id", "KI-?")
            ki_severity = ki.get("severity", "N/A")
            ki_title = ki.get("title", "")
            ki_workaround = ki.get("workaround", "")
            ki_fixed = ki.get("fixed_in_version", "N/A")
            lines.append(f"- **`{ki_id}`** (`{ki_severity}`) — {ki_title}")
            if ki_workaround:
                lines.append(f"  - *Workaround :* {ki_workaround}")
            lines.append(f"  - *Corrigé en :* `{ki_fixed}`")
    elif mode == "V2_RAG_WORKFLOW":
        lines.extend(
            [
                "",
                "---",
                "### Incidents Connus Détectés",
                "- *Aucun incident connu répertorié détecté.*",
            ]
        )

    # Gouvernance, motifs d'escalade et trace
    lines.extend(
        [
            "",
            "---",
            "### Gouvernance & Traçabilité",
            f"- **Validation humaine requise :** `{'OUI' if requires_validation else 'NON'}`",
            (
                f"- **Escalade Manager requise :** "
                f"`{'OUI (CRITIQUE / SENSIBLE)' if escalation_required else 'NON'}`"
            ),
        ]
    )
    if escalation_reasons:
        lines.append("- **Motifs d'escalade :**")
        for reason in escalation_reasons:
            lines.append(f"  - {reason}")
    lines.append(f"- **Trace ID :** `{trace_id}`")

    # Sources documentaires citées
    lines.extend(["", "---", "### Sources Documentaires Citées"])
    if sources:
        for source in sources:
            lines.append(f"- `{source}`")
    elif mode == "V2_RAG_WORKFLOW" and escalation_required:
        lines.append("- *Aucune source documentaire fiable (refus / escalade)*")
    else:
        lines.append("- *Aucune source documentaire mobilisée*")

    return "\n".join(lines)


def call_backend_chat_api(
    payload: dict[str, Any],
    access_token: Optional[str] = None,
) -> dict[str, Any]:
    """Envoie la requête conversationnelle signée par JWT au microservice `backend-api`.

    Transmet l'en-tête `Authorization: Bearer <JWT_TOKEN>` (ou à défaut un jeton
    JWT généré à la volée pour l'opérateur du payload) et retourne le dictionnaire
    JSON validé par le contrat `ChatResponse`.

    Args:
        payload: Dictionnaire conforme au schéma d'entrée `ChatRequest`.
        access_token: Jeton JWT HS256 de la session opérateur (optionnel).

    Returns:
        Le dictionnaire JSON retourné par `POST /api/v1/chat`.

    Raises:
        httpx.HTTPStatusError: Si le backend retourne un code d'erreur HTTP (401, 403, 422, 429, 502).
        httpx.RequestError: Si le microservice backend est injoignable.
    """
    settings = get_settings()
    endpoint_url = f"{settings.backend_api_url.rstrip('/')}/api/v1/chat"

    # Utilisation prioritaire du jeton JWT HS256 de la session opérateur
    token_to_send = access_token or create_access_token(
        operator_id=str(payload.get("operator_id", settings.agent_username)),
        operator_role=OperatorRole(str(payload.get("operator_role", "AGENT"))),
    )
    headers = {
        "Authorization": f"Bearer {token_to_send}",
        "Content-Type": "application/json",
    }

    with httpx.Client(timeout=settings.llm_request_timeout + 5.0) as client:
        response = client.post(endpoint_url, headers=headers, json=payload)
        response.raise_for_status()
        return response.json()


def build_human_validation_actions(
    trace_id: str,
    client_id: str,
    severity: str,
    escalation_required: bool,
) -> list[HumanAction]:
    """Construit les actions permettant la validation humaine ou l'escalade.

    Args:
        trace_id: Identifiant unique de la trace d'inférence.
        client_id: Identifiant du client concerné.
        severity: Niveau de sévérité du ticket.
        escalation_required: Booléen indiquant si l'escalade Manager est requise.

    Returns:
        Une liste de `HumanAction` affichées sous le message de réponse.
    """
    action_payload = {
        "trace_id": trace_id,
        "client_id": client_id,
        "severity": severity,
        "escalation_required": escalation_required,
    }

    return [
        HumanAction(
            name="validate_response",
            label="✅ Valider la réponse (Prêt pour envoi client)",
            payload=action_payload,
        ),
        HumanAction(
            name="escalate_response",
            label="🚨 Escalader au Responsable Support (MANAGER)",
            payload=action_payload,
        ),
        HumanAction(
            name="reject_response",
            label="❌ Rejeter / Reformuler le brouillon",
            payload=action_payload,
        ),
    ]


def build_action_feedback(
    action: HumanAction,
    operator_id: str,
    operator_role: str,
) -> str:
    """Construit le message de confirmation d'une action de validation humaine.

    Args:
        action: Action déclenchée par l'opérateur.
        operator_id: Identifiant de l'opérateur connecté.
        operator_role: Rôle métier de l'opérateur (`AGENT` ou `MANAGER`).

    Returns:
        Le message Markdown à ajouter à la conversation.
    """
    payload = action.payload
    trace_id = payload.get("trace_id", "N/A")
    client_id = payload.get("client_id", "N/A")

    if action.name == "validate_response":
        # Si une escalade est requise et que l'opérateur est simple AGENT, bloquer
        if payload.get("escalation_required") and operator_role == "AGENT":
            return (
                f"⚠️ **Validation bloquée pour le profil `AGENT` :** Le ticket `{client_id}` "
                f"(Trace `{trace_id}`) requiert une escalade vers un profil **`MANAGER`** "
                "avant toute communication externe."
            )
        return (
            f"✅ **Réponse validée** par `{operator_id}` (`{operator_role}`) "
            f"pour envoi au client **`{client_id}`** *(Trace : `{trace_id}`)*."
        )

    if action.name == "escalate_response":
        return (
            f"🚨 **Escalade enregistrée vers le Responsable Support (`MANAGER`)** "
            f"par `{operator_id}` (`{operator_role}`) — Client : **`{client_id}`**, "
            f"Sévérité : **`{payload.get('severity', 'N/A')}`**, Trace : `{trace_id}`."
        )

    return (
        f"❌ **Brouillon rejeté** par `{operator_id}` *(Trace : `{trace_id}`)*. "
        "Vous pouvez préciser votre question ou ajuster le contexte dans la barre latérale."
    )


def build_governance_banner(
    escalation_required: bool,
    client_id: str,
    trace_id: str,
    escalation_reasons: Optional[list[str]] = None,
) -> str:
    """Construit le bandeau de gouvernance ajouté à chaque réponse de l'assistant.

    Args:
        escalation_required: Indique si une escalade Manager est requise.
        client_id: Identifiant du client concerné.
        trace_id: Identifiant de la trace d'inférence.
        escalation_reasons: Motifs métier optionnels expliquant l'escalade.

    Returns:
        Le bandeau Markdown (alerte d'escalade ou rappel de validation humaine).
    """
    if escalation_required:
        banner = (
            "\n\n---\n🚨 **ALERTE GOUVERNANCE :** Ce ticket présente un caractère critique "
            "ou sensible (`escalation_required = True`). **L'envoi direct est déconseillé : "
            "veuillez escalader au Responsable Support (`MANAGER`).**"
        )
        # Ajout des motifs d'escalade détaillés sous l'alerte lorsqu'ils sont fournis
        if escalation_reasons:
            reasons_lines = "\n".join(f"- {reason}" for reason in escalation_reasons)
            banner += f"\n\n**Motifs détectés :**\n{reasons_lines}"
        return banner
    return (
        "\n\n---\n🛡️ *Validation humaine requise avant toute communication "
        f"externe au client `{client_id}` (Trace : `{trace_id}`).* "
    )


# ==============================================================================
# Interface Streamlit
# ==============================================================================


def init_session_state() -> None:
    """Initialise les clés de `st.session_state` absentes (opérateur, contexte, historique)."""
    defaults: dict[str, Any] = {
        "operator": None,
        "session_id": f"sess-{uuid.uuid4().hex[:10]}",
        "client_id": DEFAULT_CLIENT_ID,
        "severity": DEFAULT_SEVERITY,
        "messages": [],
        "last_response": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def render_login() -> None:
    """Affiche le formulaire de connexion et enregistre l'opérateur en session."""
    st.title("Support Produit - Nexus Platform")
    st.caption("Connexion opérateur requise.")
    with st.form("login"):
        username = st.text_input("Identifiant")
        password = st.text_input("Mot de passe", type="password")
        submitted = st.form_submit_button("Se connecter")

    if submitted:
        operator = authenticate_operator(username, password)
        if operator is None:
            st.error("Identifiant ou mot de passe invalide.")
            return
        st.session_state.operator = operator
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    f"Bonjour **{operator.identifier}** (Profil : `{operator.role}`).\n\n"
                    f"Le contexte actif est initialisé sur le client **`{DEFAULT_CLIENT_ID}`** "
                    f"avec une sévérité **`{DEFAULT_SEVERITY}`** (modifiable dans la barre "
                    "latérale).\n\n"
                    "> **Rappel de gouvernance :** Toute réponse proposée par cet assistant "
                    "doit faire l'objet d'une validation humaine explicite avant envoi au client."
                ),
            }
        ]
        st.rerun()


def on_context_change() -> None:
    """Ajoute une notification à la conversation quand le client ou la sévérité change."""
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": (
                f"⚙️ **Contexte ticket mis à jour :** Client = `{st.session_state.client_id}` | "
                f"Sévérité = `{st.session_state.severity}`."
            ),
        }
    )


def render_action_buttons(message_index: int, operator: OperatorSession) -> None:
    """Affiche les boutons de validation humaine sous la dernière réponse de l'assistant.

    Args:
        message_index: Position du message dans `st.session_state.messages`.
        operator: Opérateur connecté.
    """
    message = st.session_state.messages[message_index]
    actions: list[HumanAction] = message["actions"]
    for action in actions:
        if st.button(action.label, key=f"{action.name}-{message_index}"):
            message["actions"] = []
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": build_action_feedback(
                        action, operator.identifier, operator.role
                    ),
                }
            )
            st.rerun()


def handle_user_message(prompt: str, operator: OperatorSession) -> None:
    """Interroge le backend, puis ajoute la question et la réponse à la conversation.

    Args:
        prompt: Question saisie par l'opérateur.
        operator: Opérateur connecté.
    """

    # gestion du message vide ou uniquement composé d'espaces
    # si on ne fait pas ça, le backend retourne une erreur 422 pour tous les prompts suivants à cause de l'historique
    prompt = prompt.strip()
    if not prompt:
        return

    client_id = st.session_state.client_id
    severity = st.session_state.severity
    history = [
        {"role": m["role"], "content": m.get("history_content", m["content"])}
        for m in st.session_state.messages
        if m.get("in_history")
    ]
    request_payload: dict[str, Any] = {
        "session_id": st.session_state.session_id,
        "operator_id": operator.identifier,
        "operator_role": operator.role,
        "client_id": client_id,
        "severity": severity,
        "message": prompt,
        "history": history,
    }

    question = {"role": "user", "content": prompt, "in_history": False}
    st.session_state.messages.append(question)

    try:
        with st.spinner("Interrogation de l'assistant..."):
            response_data = call_backend_chat_api(
                payload=request_payload,
                access_token=operator.access_token,
            )
    except httpx.HTTPStatusError as http_err:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": (
                    f"⚠️ **Erreur API Backend (`HTTP {http_err.response.status_code}`) :**\n"
                    f"```json\n{http_err.response.text}\n```"
                ),
            }
        )
        return
    except Exception as exc:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": (
                    f"❌ **Impossible de joindre le microservice `backend-api` :** `{exc}`"
                ),
            }
        )
        return

    answer_text = str(response_data.get("answer", "")) # le backend peut renvoyer None si le prompt est vide ou uniquement des espaces, on utilisera answer_text dans history_content pour ne pas polluer l'historique avec des messages vides
    question["in_history"] = bool(answer_text.strip())
    trace_id = str(response_data.get("trace_id", "N/A"))
    escalation_required = bool(response_data.get("escalation_required", False))
    escalation_reasons = (
        (response_data.get("client_context") or {}).get("escalation_reasons") or []
    )

    st.session_state.last_response = response_data
    # La réponse brute est conservée dans l'historique envoyé au backend ;
    # le bandeau de gouvernance et ses motifs ne sont ajoutés qu'à l'affichage.
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text
            + build_governance_banner(
                escalation_required=escalation_required,
                client_id=client_id,
                trace_id=trace_id,
                escalation_reasons=escalation_reasons,
            ),
            "history_content": answer_text,
            "in_history": bool(answer_text.strip()),
            "actions": build_human_validation_actions(
                trace_id=trace_id,
                client_id=client_id,
                severity=severity,
                escalation_required=escalation_required,
            ),
        }
    )


def main() -> None:
    """Point d'entrée Streamlit : connexion, barre latérale de contexte et conversation."""
    st.set_page_config(
        page_title="Support Produit - Nexus Platform",
        layout="wide",
    )
    init_session_state()

    operator: Optional[OperatorSession] = st.session_state.operator
    if operator is None:
        render_login()
        return

    with st.sidebar:
        st.header("Contexte Support Nexus")
        st.selectbox(
            "Client concerné par le ticket (CLI-001 à CLI-015)",
            CLIENT_ID_OPTIONS,
            key="client_id",
            on_change=on_context_change,
        )
        st.selectbox(
            "Niveau de sévérité du ticket (SLA)",
            SEVERITY_OPTIONS,
            key="severity",
            on_change=on_context_change,
        )
        context_placeholder = st.empty()
        if st.button("Se déconnecter"):
            for key in ("operator", "messages", "last_response", "session_id"):
                del st.session_state[key]
            st.rerun()

    st.title("Support Produit - Nexus Platform")

    last_message_index = len(st.session_state.messages) - 1
    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("actions") and index == last_message_index:
                render_action_buttons(index, operator)

    if prompt := st.chat_input("Posez votre question support..."):
        handle_user_message(prompt, operator)
        st.rerun()

    # Rendu en dernier pour refléter la réponse la plus récente
    context_placeholder.markdown(
        build_sidebar_markdown(
            operator_id=operator.identifier,
            operator_role=operator.role,
            client_id=st.session_state.client_id,
            severity=st.session_state.severity,
            response_data=st.session_state.last_response,
        )
    )


if __name__ == "__main__":
    main()


__all__ = [
    "CLIENT_ID_OPTIONS",
    "SEVERITY_OPTIONS",
    "authenticate_operator",
    "build_action_feedback",
    "build_governance_banner",
    "build_human_validation_actions",
    "build_sidebar_markdown",
    "call_backend_chat_api",
    "format_sla_hours",
    "format_version_status_badge",
    "verify_credentials_constant_time",
]
