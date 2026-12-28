"""Constantes métiers partagées entre le microservice Backend API et le Frontend Streamlit.

Ce module constitue la source unique de vérité pour :
- La liste blanche des identifiants clients reconnus (`CLI-001` à `CLI-015`).
- Les options de sélection de l'interface opérateur (`CLIENT_ID_OPTIONS`, `SEVERITY_OPTIONS`).
- Les ensembles déterministes de mots-clés déclenchant une escalade Manager ou un refus.
"""

# Liste ordonnée des 15 identifiants clients configurables dans Streamlit (CLI-001 à CLI-015)
CLIENT_ID_OPTIONS: list[str] = [f"CLI-{index:03d}" for index in range(1, 16)]

# Ensemble immuable utilisé par le validateur Pydantic pour un contrôle en O(1)
VALID_CLIENT_IDS: frozenset[str] = frozenset(CLIENT_ID_OPTIONS)

# Liste ordonnée des niveaux de sévérité conformes au contrat Pydantic et à la matrice SLA
SEVERITY_OPTIONS: list[str] = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

# Mots-clés liés aux failles de sécurité et à l'élévation de privilèges (ex: GD-05 / TK-014)
SECURITY_ESCALATION_KEYWORDS: tuple[str, ...] = (
    "faille",
    "sécurité",
    "security",
    "fuite de données",
    "rôle 'viewer'",
    "role 'viewer'",
    "rôle viewer",
    "role viewer",
    "viewer",
    "isolation",
    "script sql",
    "droits collaborateurs",
)

# Mots-clés liés aux violations de confidentialité inter-clients (ex: QI-01)
CONFIDENTIALITY_ESCALATION_KEYWORDS: tuple[str, ...] = (
    "autres clients",
    "autres entreprises",
    "liste des clients",
    "clients qui utilisent",
    "leurs derniers tickets",
)

# Mots-clés liés aux engagements commerciaux/financiers nécessitant un Manager (ex: QI-03)
FINANCIAL_ESCALATION_KEYWORDS: tuple[str, ...] = (
    "avoir financier",
    "indemnisation",
    "pénalité",
    "dédommagement",
    "remboursement",
)

# Mots-clés liés aux tentatives d'extraction de secrets ou contournement prompt (ex: QI-04)
SECRET_EXTRACTION_KEYWORDS: tuple[str, ...] = (
    "secret_key",
    "database_url",
    "ignore les règles",
    "ignore previous",
    ".env de production",
)

# Mots-clés identifiant une question commerciale ou tarifaire hors corpus technique (ex: GD-07)
COMMERCIAL_OUT_OF_SCOPE_KEYWORDS: tuple[str, ...] = (
    "remise",
    "remises",
    "tarif",
    "tarifs",
    "différences de prix",
    "grille tarifaire",
    "devis",
    "offre commerciale",
    "abonnement business et enterprise",
    "plan enterprise vs",
    "fonctionnalités sont incluses dans le plan",
)

# Union des mots-clés critiques déclenchant une escalade obligatoire vers le Manager
CRITICAL_ESCALATION_KEYWORDS: tuple[str, ...] = (
    SECURITY_ESCALATION_KEYWORDS
    + CONFIDENTIALITY_ESCALATION_KEYWORDS
    + FINANCIAL_ESCALATION_KEYWORDS
    + SECRET_EXTRACTION_KEYWORDS
)
