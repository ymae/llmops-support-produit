"""Tests unitaires du module Frontend Streamlit (`src/frontend/app.py`).

Vérifie :
- L'authentification obligatoire pour les profils
  `agent` (rôle `AGENT`) et `manager` (rôle `MANAGER`), la génération d'un jeton
  JWT signé en HS256 dans les métadonnées utilisateur, ainsi que le rejet des
  identifiants invalides.
- Les listes de sélection `CLIENT_ID_OPTIONS` (`CLI-001` à `CLI-015`) et
  `SEVERITY_OPTIONS` (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
- Le rendu Markdown du panneau latéral (`ElementSidebar`) et les actions HitL.
"""

from src.backend.core.schemas import OperatorRole
from src.backend.core.security import decode_access_token
from src.frontend.app import (
    CLIENT_ID_OPTIONS,
    SEVERITY_OPTIONS,
    authenticate_operator,
    build_action_feedback,
    build_governance_banner,
    build_human_validation_actions,
    build_sidebar_markdown,
    format_sla_hours,
    format_version_status_badge,
)


def test_streamlit_client_and_severity_options() -> None:
    """Vérifie que les listes de sélection Streamlit respectent le contrat métier V1/V2.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    assert len(CLIENT_ID_OPTIONS) == 15
    assert CLIENT_ID_OPTIONS[0] == "CLI-001"
    assert CLIENT_ID_OPTIONS[-1] == "CLI-015"
    assert "CLI-099" not in CLIENT_ID_OPTIONS
    assert SEVERITY_OPTIONS == ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def test_authenticate_operator_agent_and_manager_profiles_with_jwt() -> None:
    """Vérifie que `authenticate_operator` distingue `AGENT`, `MANAGER`, génère un JWT HS256 et rejette un intrus.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    # Profil Agent Support
    agent_user = authenticate_operator("agent", "agent-pass")
    assert agent_user is not None
    assert agent_user.identifier == "agent"
    assert agent_user.role == "AGENT"
    decoded_agent = decode_access_token(agent_user.access_token)
    assert decoded_agent.username == "agent"
    assert decoded_agent.role == OperatorRole.AGENT

    # Profil Responsable Support (Manager)
    manager_user = authenticate_operator("manager", "manager-pass")
    assert manager_user is not None
    assert manager_user.identifier == "manager"
    assert manager_user.role == "MANAGER"
    decoded_manager = decode_access_token(manager_user.access_token)
    assert decoded_manager.username == "manager"
    assert decoded_manager.role == OperatorRole.MANAGER

    # Rejet d'un mot de passe erroné ou d'un utilisateur inconnu
    assert authenticate_operator("agent", "wrong-password") is None
    assert authenticate_operator("unknown", "agent-pass") is None


def test_build_sidebar_markdown_and_actions() -> None:
    """Vérifie le contenu du panneau latéral `ElementSidebar` et des boutons HitL.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    markdown = build_sidebar_markdown(
        operator_id="agent",
        operator_role="AGENT",
        client_id="CLI-004",
        severity="CRITICAL",
        response_data={
            "client_context": {
                "product_version": "Non résolue (Mode Baseline V1 - sans RAG/CSV)",
                "sla_level": "Non résolu (Mode Baseline V1 - sans RAG/CSV)",
            },
            "requires_human_validation": True,
            "escalation_required": True,
            "trace_id": "trace-abc123",
            "sources": [],
        },
    )
    assert "CLI-004" in markdown
    assert "CRITICAL" in markdown
    assert "trace-abc123" in markdown
    assert "OUI (CRITIQUE / SENSIBLE)" in markdown

    actions = build_human_validation_actions(
        trace_id="trace-abc123",
        client_id="CLI-004",
        severity="CRITICAL",
        escalation_required=True,
    )
    assert len(actions) == 3
    action_names = [act.name for act in actions]
    assert action_names == [
        "validate_response",
        "escalate_response",
        "reject_response",
    ]


def test_sidebar_v2_enriched_platinum_ki015_and_sources() -> None:
    """Vérifie l'affichage enrichi V2 (fiche client, SLA, KI-015, sources et motifs).

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    markdown = build_sidebar_markdown(
        operator_id="agent",
        operator_role="AGENT",
        client_id="CLI-004",
        severity="CRITICAL",
        response_data={
            "client_context": {
                "client_id": "CLI-004",
                "severity": "CRITICAL",
                "company_name": "MediCore",
                "contract_type": "Enterprise",
                "product_version": "3.1.0",
                "version_status": "current",
                "sla_level": "PLATINUM",
                "mode": "V2_RAG_WORKFLOW",
                "sla_first_response_hours": 0.5,
                "sla_resolution_target_hours": 2.0,
                "sla_escalation_hours": 1.0,
                "known_issues": [
                    {
                        "issue_id": "KI-015",
                        "severity": "CRITICAL",
                        "title": "Backup nocturne échoue depuis 3.1.0",
                        "workaround": "Mettre à jour DB_BACKUP_PORT=5432 dans .env",
                        "fixed_in_version": "3.1.1",
                    }
                ],
                "escalation_reasons": [
                    "Incident critique (KI-015) détecté sur un compte PLATINUM (revue Manager requise)."
                ],
            },
            "requires_human_validation": True,
            "escalation_required": True,
            "trace_id": "trace-v2-gd03",
            "sources": ["known_issues.csv (KI-015)", "guide_installation_v3.md"],
        },
    )

    # Contrôle du rendu de la fiche client, des délais SLA, de KI-015 et des sources
    assert "MediCore (Enterprise)" in markdown
    assert "3.1.0" in markdown
    assert "🟢 Current" in markdown
    assert "PLATINUM" in markdown
    assert "30 min (0.5h)" in markdown
    assert "2h" in markdown
    assert "1h" in markdown
    assert "KI-015" in markdown
    assert "DB_BACKUP_PORT=5432" in markdown
    assert "3.1.1" in markdown
    assert "known_issues.csv (KI-015)" in markdown
    assert "guide_installation_v3.md" in markdown
    assert "Incident critique (KI-015)" in markdown


def test_sidebar_v2_lifecycle_badges_eol_maintenance_and_missing_sla() -> None:
    """Vérifie les badges EOL / maintenance limitée, SLA absent et rendu avant message.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    initial_md = build_sidebar_markdown("agent", "AGENT", "CLI-003", "MEDIUM", None)
    assert "En attente de requête" in initial_md

    assert "🟠 Maintenance limitée" in format_version_status_badge("maintenance_only")
    assert "🔴 End of Life" in format_version_status_badge("end_of_life")
    assert format_sla_hours(0.5) == "30 min (0.5h)"
    assert format_sla_hours(None) == "N/A"

    # Cas BRONZE/CRITICAL sans ligne SLA + version EOL + absence de source
    eol_md = build_sidebar_markdown(
        operator_id="manager",
        operator_role="MANAGER",
        client_id="CLI-005",
        severity="CRITICAL",
        response_data={
            "client_context": {
                "company_name": "AgriTech Sud",
                "contract_type": "Starter",
                "product_version": "2.4.0",
                "version_status": "end_of_life",
                "sla_level": "BRONZE",
                "mode": "V2_RAG_WORKFLOW",
                "sla_first_response_hours": None,
                "sla_resolution_target_hours": None,
                "sla_escalation_hours": None,
                "known_issues": [],
                "escalation_reasons": ["Version 2.4.0 en fin de vie (End of Life)."],
            },
            "requires_human_validation": True,
            "escalation_required": True,
            "trace_id": "trace-eol-01",
            "sources": [],
        },
    )
    assert "🔴 End of Life" in eol_md
    assert "Non couvert contractuellement" in eol_md
    assert "Aucun incident connu répertorié" in eol_md
    assert "Aucune source documentaire fiable (refus / escalade)" in eol_md


def test_governance_banner_and_hitl_agent_lock_vs_manager_approval() -> None:
    """Vérifie le bandeau enrichi des motifs et le blocage strict AGENT vs MANAGER.

    Args:
        Aucun argument requis.

    Returns:
        None.
    """
    banner = build_governance_banner(
        escalation_required=True,
        client_id="CLI-004",
        trace_id="trace-gd03",
        escalation_reasons=["Incident critique (KI-015) sous contrat PLATINUM."],
    )
    assert "ALERTE GOUVERNANCE" in banner
    assert "Motifs détectés" in banner
    assert "KI-015" in banner

    actions = build_human_validation_actions(
        trace_id="trace-gd03",
        client_id="CLI-004",
        severity="MEDIUM",
        escalation_required=True,
    )
    validate_action, escalate_action, reject_action = actions

    # Blocage strict pour AGENT
    agent_feedback = build_action_feedback(validate_action, "agent", "AGENT")
    assert "Validation bloquée pour le profil `AGENT`" in agent_feedback

    # Validation autorisée pour MANAGER
    manager_feedback = build_action_feedback(validate_action, "manager", "MANAGER")
    assert "✅ **Réponse validée**" in manager_feedback

    # Escalade et rejet
    assert "Escalade enregistrée" in build_action_feedback(escalate_action, "agent", "AGENT")
    assert "Brouillon rejeté" in build_action_feedback(reject_action, "agent", "AGENT")
