"""Repository SQL déterministe pour le profil client, la version, le SLA et les incidents connus.

Ce module exécute des requêtes paramétrées sur les 4 tables métier relationnelles
(`clients`, `product_versions`, `sla_matrix`, `known_issues`) dans PostgreSQL afin
d'alimenter de manière déterministe le workflow RAG V2.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
import re
from typing import Any, Optional

from src.backend.core.config import Settings, get_settings
from src.backend.db.connection import get_db_connection


# Mots vides français/anglais et opérateurs logiques filtrés avant websearch_to_tsquery
_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "ai",
        "ainsi",
        "alors",
        "and",
        "apres",
        "après",
        "as",
        "au",
        "aucun",
        "aucune",
        "aux",
        "avant",
        "avec",
        "avoir",
        "bon",
        "car",
        "ce",
        "cela",
        "ces",
        "cet",
        "cette",
        "ceux",
        "chez",
        "comme",
        "comment",
        "dans",
        "de",
        "depuis",
        "des",
        "doit",
        "donc",
        "du",
        "elle",
        "elles",
        "en",
        "entre",
        "est",
        "et",
        "etaient",
        "etait",
        "ete",
        "etre",
        "être",
        "faire",
        "fait",
        "faut",
        "for",
        "from",
        "il",
        "ils",
        "into",
        "je",
        "la",
        "le",
        "les",
        "leur",
        "leurs",
        "lors",
        "lorsque",
        "ma",
        "mais",
        "me",
        "mes",
        "moi",
        "moins",
        "mon",
        "ne",
        "ni",
        "nos",
        "not",
        "notre",
        "nous",
        "on",
        "ont",
        "or",
        "ou",
        "où",
        "par",
        "pas",
        "plus",
        "pour",
        "pourquoi",
        "quand",
        "que",
        "quel",
        "quelle",
        "quelles",
        "quels",
        "qui",
        "quoi",
        "sa",
        "sans",
        "se",
        "ses",
        "si",
        "son",
        "sont",
        "sous",
        "sur",
        "ta",
        "tes",
        "the",
        "ton",
        "tous",
        "tout",
        "toute",
        "toutes",
        "tres",
        "très",
        "tu",
        "un",
        "une",
        "vers",
        "via",
        "vos",
        "votre",
        "vous",
        "with",
        "y",
    }
)

# Motif détectant les tokens techniques prioritaires (routes API, KI-xxx, ENV_VAR, PascalCase/camelCase)
_TECHNICAL_TOKEN_PATTERN = re.compile(
    r"(^/[a-zA-Z0-9_./-]+$|^[A-Za-z]+-\d+$|^[A-Z][A-Z0-9_]{2,}$|^[a-zA-Z]+_[a-zA-Z0-9_]+$|^[A-Za-z]*[a-z][A-Z][A-Za-z0-9]*$|^[a-z0-9]+\.[a-z0-9.]+$|^\d{3,5}$)"
)


def build_french_websearch_query(raw_query: str, max_tokens: int = 20) -> str:
    """Construit une requête `OR` sécurisée pour `websearch_to_tsquery('french', ...)`.

    Nettoie les opérateurs spéciaux susceptibles de perturber `websearch_to_tsquery`
    (guillemets, tirets initiaux de négation, ponctuation) et priorise les tokens
    techniques (`KI-xxx`, `/api/v2/export`, `SMTP_TLS`, `DataConnector`, ports)
    afin qu'un ticket verbeux reste rappelé en recherche lexicale.

    Args:
        raw_query: Texte brut du ticket ou de la question support.
        max_tokens: Nombre maximal de tokens retenus dans l'expression `OR`.

    Returns:
        Chaîne formatée `token1 OR token2 OR ...`, ou `""` si aucun token valide.
    """
    if not raw_query or not raw_query.strip():
        return ""

    # Remplacement des séparateurs hors '/', '-', '_', '.' pour préserver routes et codes
    sanitized = re.sub(r"[=\"'’`«»…→()\[\]{}<>:;?!,*+&|\\]+", " ", raw_query)

    technical_tokens: list[str] = []
    regular_tokens: list[str] = []
    seen_lower: set[str] = set()

    for raw_part in sanitized.split():
        # Retire les tirets en début/fin qui seraient interprétés comme négation websearch
        token = raw_part.strip(".-_")
        if raw_part.startswith("/") and len(raw_part.strip(".")) > 1:
            token = raw_part.rstrip(".-_")
            if not token.startswith("/"):
                token = "/" + token.lstrip("/")

        if not token or len(token) < 2:
            continue

        lowered = token.lower()
        if lowered in _FTS_STOPWORDS or lowered in seen_lower:
            continue

        seen_lower.add(lowered)
        if _TECHNICAL_TOKEN_PATTERN.match(token):
            technical_tokens.append(token)
        else:
            regular_tokens.append(token)

    selected = (technical_tokens + regular_tokens)[:max_tokens]
    return " OR ".join(selected)


def _coerce_embedding_list(raw_embedding: Any) -> Optional[list[float]]:
    """Convertit un vecteur PostgreSQL (`DOUBLE PRECISION[]`, NumPy, chaîne ou séquence) en `list[float]`.

    Args:
        raw_embedding: Valeur lue depuis la colonne `embedding` de PostgreSQL.

    Returns:
        Liste de flottants ou `None` si le vecteur est absent.
    """
    if raw_embedding is None:
        return None
    if hasattr(raw_embedding, "tolist"):
        return [float(coord) for coord in raw_embedding.tolist()]
    if hasattr(raw_embedding, "to_list"):
        return [float(coord) for coord in raw_embedding.to_list()]
    if isinstance(raw_embedding, str):
        cleaned = raw_embedding.strip().strip("[]{}")
        return [float(coord) for coord in cleaned.split(",") if coord.strip()]
    return [float(coord) for coord in raw_embedding]


@dataclass(frozen=True)
class ClientProfile:
    """Profil déterministe d'un client issu de la table `clients`.

    Attributes:
        client_id: Identifiant unique du client (`CLI-001` à `CLI-015`).
        company_name: Raison sociale de l'entreprise cliente.
        industry: Secteur d'activité.
        contract_type: Niveau d'offre commerciale (`Enterprise`, `Business`, `Starter`).
        product_version: Version exacte déployée chez le client (ex: `3.1.0`, `2.4.2`).
        sla_tier: Niveau de SLA contractuel (`PLATINUM`, `GOLD`, `SILVER`, `BRONZE`).
        employees: Effectif déclaré.
        onboarding_date: Date de mise en production du compte client.
    """

    client_id: str
    company_name: str
    industry: str
    contract_type: str
    product_version: str
    sla_tier: str
    employees: int
    onboarding_date: date


@dataclass(frozen=True)
class ProductVersionInfo:
    """Informations de cycle de vie d'une version issue de `product_versions`.

    Attributes:
        version_id: Identifiant interne de version (`VER-001`..`VER-008`).
        version_name: Numéro de version exact (`2.4.2`, `3.1.0`, etc.).
        release_date: Date de publication de la version.
        status: Statut (`current`, `supported`, `maintenance_only`, `end_of_life`, `beta`).
        lts: Indique s'il s'agit d'une version Long Term Support.
        breaking_changes: Indique si la version introduit des ruptures de compatibilité.
    """

    version_id: str
    version_name: str
    release_date: date
    status: str
    lts: bool
    breaking_changes: bool


@dataclass(frozen=True)
class SlaTarget:
    """Engagements horaires issus de la matrice `sla_matrix`.

    Attributes:
        sla_tier: Palier SLA du client.
        severity: Niveau de sévérité du ticket.
        first_response_hours: Délai maximal de première réponse en heures.
        resolution_target_hours: Délai cible de résolution en heures.
        escalation_hours: Délai limite avant escalade automatique en heures.
    """

    sla_tier: str
    severity: str
    first_response_hours: float
    resolution_target_hours: float
    escalation_hours: float


@dataclass(frozen=True)
class KnownIssueRecord:
    """Enregistrement d'incident connu filtré sur la version exacte du client.

    Attributes:
        issue_id: Code de l'incident connu (`KI-001`..`KI-016`).
        affected_versions: Liste des versions logicielles affectées.
        component: Composant logiciel impacté.
        title: Intitulé court du problème.
        symptoms: Description des symptômes observés.
        workaround: Solution de contournement officielle.
        fixed_in_version: Version contenant le correctif définitif.
        severity: Criticité intrinsèque répertoriée pour cet incident.
        embedding: Vecteur 384d stocké en base pour le matching sémantique.
        fts_score: Score lexical PostgreSQL `ts_rank_cd` calculé face à la requête.
    """

    issue_id: str
    affected_versions: list[str]
    component: str
    title: str
    symptoms: str
    workaround: str
    fixed_in_version: str
    severity: str
    embedding: Optional[list[float]]
    fts_score: float = 0.0


@dataclass(frozen=True)
class DeterministicLookupBundle:
    """Agrégat des résultats déterministes SQL récupérés pour un ticket donné.

    Attributes:
        client: Profil client trouvé dans `clients` (ou `None` si absent).
        version: Métadonnées de cycle de vie issues de `product_versions`.
        sla: Objectifs horaires issus de `sla_matrix` (ou `None` si non défini, ex: BRONZE/CRITICAL).
        version_known_issues: Incidents connus affectant exactement la version du client.
    """

    client: Optional[ClientProfile]
    version: Optional[ProductVersionInfo]
    sla: Optional[SlaTarget]
    version_known_issues: list[KnownIssueRecord]


class SupportRepository:
    """Accès SQL déterministe en lecture aux tables métier dans PostgreSQL."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        db_connection_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        """Initialise le repository avec configuration et fabrique de connexion injectables.

        Args:
            settings: Instance `Settings`. Utilise `get_settings()` si omis.
            db_connection_factory: Context manager ouvrant une connexion PostgreSQL.
        """
        self._settings = settings or get_settings()
        self._db_connection_factory = db_connection_factory or (
            lambda: get_db_connection(self._settings.POSTGRES_URI)
        )

    def get_client_profile(
        self,
        conn: Any,
        client_id: str,
    ) -> Optional[ClientProfile]:
        """Récupère le profil d'un client par son identifiant exact.

        Args:
            conn: Connexion PostgreSQL active.
            client_id: Identifiant client normalisé (`CLI-001`..`CLI-015`).

        Returns:
            Une instance `ClientProfile` ou `None` si le client est introuvable.
        """
        sql = """
            SELECT
                client_id, company_name, industry, contract_type,
                product_version, sla_tier, employees, onboarding_date
            FROM clients
            WHERE client_id = %s;
        """
        with conn.cursor() as cur:
            cur.execute(sql, (client_id,))
            row = cur.fetchone()
        if row is None:
            return None
        return ClientProfile(
            client_id=str(row[0]),
            company_name=str(row[1]),
            industry=str(row[2]),
            contract_type=str(row[3]),
            product_version=str(row[4]),
            sla_tier=str(row[5]),
            employees=int(row[6]),
            onboarding_date=row[7],
        )

    def get_product_version(
        self,
        conn: Any,
        version_name: str,
    ) -> Optional[ProductVersionInfo]:
        """Récupère l'état du cycle de vie d'une version produit depuis `product_versions`.

        Args:
            conn: Connexion PostgreSQL active.
            version_name: Numéro de version déployé (ex: `2.4.2`, `3.1.0`).

        Returns:
            Une instance `ProductVersionInfo` ou `None` si la version est absente.
        """
        sql = """
            SELECT
                version_id, version_name, release_date, status, lts, breaking_changes
            FROM product_versions
            WHERE version_name = %s;
        """
        with conn.cursor() as cur:
            cur.execute(sql, (version_name,))
            row = cur.fetchone()
        if row is None:
            return None
        return ProductVersionInfo(
            version_id=str(row[0]),
            version_name=str(row[1]),
            release_date=row[2],
            status=str(row[3]),
            lts=bool(row[4]),
            breaking_changes=bool(row[5]),
        )

    def get_sla_target(
        self,
        conn: Any,
        sla_tier: str,
        severity: str,
    ) -> Optional[SlaTarget]:
        """Récupère les délais contractuels SLA pour un couple `(sla_tier, severity)`.

        Args:
            conn: Connexion PostgreSQL active.
            sla_tier: Niveau de contrat (`PLATINUM`, `GOLD`, `SILVER`, `BRONZE`).
            severity: Sévérité du ticket (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).

        Returns:
            Une instance `SlaTarget` ou `None` si la combinaison n'existe pas (ex: BRONZE/CRITICAL).
        """
        sql = """
            SELECT
                sla_tier, severity, first_response_hours,
                resolution_target_hours, escalation_hours
            FROM sla_matrix
            WHERE sla_tier = %s AND severity = %s;
        """
        with conn.cursor() as cur:
            cur.execute(sql, (sla_tier, severity))
            row = cur.fetchone()
        if row is None:
            return None
        return SlaTarget(
            sla_tier=str(row[0]),
            severity=str(row[1]),
            first_response_hours=float(row[2]),
            resolution_target_hours=float(row[3]),
            escalation_hours=float(row[4]),
        )

    def get_known_issues_for_version(
        self,
        conn: Any,
        product_version: str,
        fts_query: str,
    ) -> list[KnownIssueRecord]:
        """Récupère les incidents connus affectant strictement la version déployée du client.

        Args:
            conn: Connexion PostgreSQL active.
            product_version: Version exacte du client (ex: `3.1.0`, `2.4.2`).
            fts_query: Requête `OR` sécurisée pour `websearch_to_tsquery('french', ...)`.

        Returns:
            Liste des `KnownIssueRecord` applicables à cette version avec leur score lexical.
        """
        sql = """
            SELECT
                issue_id, affected_versions, component, title,
                symptoms, workaround, fixed_in_version, severity, embedding,
                CASE
                    WHEN %(fts_query)s <> '' AND fts_content @@ websearch_to_tsquery('french', %(fts_query)s)
                    THEN ts_rank_cd(fts_content, websearch_to_tsquery('french', %(fts_query)s))
                    ELSE 0.0
                END AS fts_score
            FROM known_issues
            WHERE %(product_version)s = ANY(affected_versions)
            ORDER BY issue_id ASC;
        """
        with conn.cursor() as cur:
            cur.execute(
                sql,
                {
                    "product_version": product_version,
                    "fts_query": fts_query,
                },
            )
            rows = cur.fetchall()

        records: list[KnownIssueRecord] = []
        for row in rows:
            records.append(
                KnownIssueRecord(
                    issue_id=str(row[0]),
                    affected_versions=[str(ver) for ver in (row[1] or [])],
                    component=str(row[2]),
                    title=str(row[3]),
                    symptoms=str(row[4]),
                    workaround=str(row[5]),
                    fixed_in_version=str(row[6]),
                    severity=str(row[7]),
                    embedding=_coerce_embedding_list(row[8]),
                    fts_score=float(row[9] or 0.0),
                )
            )
        return records

    def fetch_ticket_context(
        self,
        client_id: str,
        severity: str,
        raw_query: str,
    ) -> DeterministicLookupBundle:
        """Récupère en une session SQL le profil client, sa version, son SLA et ses `KI-xxx`.

        Args:
            client_id: Identifiant client validé (`CLI-001`..`CLI-015`).
            severity: Sévérité du ticket (`LOW`..`CRITICAL`).
            raw_query: Message soumis par l'opérateur support.

        Returns:
            Un `DeterministicLookupBundle` complet prêt pour l'évaluation métier V2.
        """
        fts_query = build_french_websearch_query(raw_query)

        with self._db_connection_factory() as conn:
            client = self.get_client_profile(conn, client_id)
            if client is None:
                return DeterministicLookupBundle(
                    client=None,
                    version=None,
                    sla=None,
                    version_known_issues=[],
                )

            version = self.get_product_version(conn, client.product_version)
            sla = self.get_sla_target(conn, client.sla_tier, severity)
            version_issues = self.get_known_issues_for_version(
                conn=conn,
                product_version=client.product_version,
                fts_query=fts_query,
            )

        return DeterministicLookupBundle(
            client=client,
            version=version,
            sla=sla,
            version_known_issues=version_issues,
        )
