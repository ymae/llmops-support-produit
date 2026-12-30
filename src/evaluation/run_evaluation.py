"""
Appelle le chatbot avec le jeu d'évaluation `donnees/jeux_evaluation/eval_tickets.csv` 
et produit un rapport Evidently et un CSV de réponses.
Concernant le rapport Evidently, il contient :
  - des descripteurs Evidently sur la réponse (longueur, OOV, sentiment, refus, PII email) ;
  - deux scores métier : 
        - Keywords_Rate : part des mots attendus présents dans la réponse, 
        - KnownIssue_OK : issue connue (KI-xxx) correctement citée.
Les rapports sont générés dans `reports/` (en HTML et JSON).
"""
import os
import re
import uuid
from pathlib import Path

import httpx
import pandas as pd
from src.backend.core.config import get_settings
from evidently import DataDefinition, Dataset, Report
from evidently.descriptors import OOVWordsPercentage, RegExp, Sentiment, TextLength
from evidently.presets import TextEvals, DataSummaryPreset, DataDriftPreset

ROOT = Path(__file__).resolve().parents[2]
EVAL_CSV = ROOT / "donnees" / "jeux_evaluation" / "eval_tickets.csv"
REPORTS_DIR = ROOT / "reports"
ANSWERS_CSV = REPORTS_DIR / "evaluation_answers.csv"
REFERENCE_CSV = REPORTS_DIR / "evaluation_answers_reference.csv"
# Scores métier suivis dans le rapport (statistiques) et surveillés pour la dérive
SCORE_COLUMNS = ["Keywords_Rate", "KnownIssue_OK"]

BACKEND_URL = os.getenv("BACKEND_API_URL", "http://localhost:8080")
USERNAME = os.getenv("AGENT_USERNAME", "agent")
PASSWORD = os.getenv("AGENT_PASSWORD", "agent-pass")
CLIENT_ID = os.getenv("EVAL_CLIENT_ID", "CLI-003")
SEVERITY = os.getenv("EVAL_SEVERITY", "MEDIUM")

EMAIL_REGEX = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
REFUSAL_REGEX = r"(?i)(cannot answer|don't know|do not know|je ne sais pas|impossible de répondre)"
KNOWN_ISSUE_REGEX = re.compile(r"KI-\d{3}")
# Tirets Unicode (U+2010 à U+2015 dont le trait d'union insécable U+2011, et le signe moins U+2212)
# que le LLM peut produire à la place du "-" ASCII (ex. "KI‑003").
UNICODE_DASHES_REGEX = re.compile(r"[\u002D\u2010-\u2015\u2212]")


def login(client: httpx.Client) -> str:
    """Obtient un jeton JWT pour l'authentification"""
    resp = client.post("/api/v1/auth/login", json={"username": USERNAME, "password": PASSWORD})
    resp.raise_for_status()
    return resp.json()["access_token"]


def ask_chatbot(client: httpx.Client, token: str, ticket: str) -> dict:
    """Envoie un ticket au chatbot et retourne la réponse (answer, sources)"""
    payload = {
        "session_id": f"eval-{uuid.uuid4().hex[:8]}",
        "operator_id": USERNAME,
        "operator_role": "AGENT",
        "client_id": CLIENT_ID,
        "severity": SEVERITY,
        "message": ticket,
        "history": [],
    }
    resp = client.post("/api/v1/chat", json=payload, headers={"Authorization": f"Bearer {token}"})
    resp.raise_for_status()
    return resp.json()


def keywords_rate(answer: str, expected: str) -> float:
    """Calcule la part des mots-clés attendus présents dans la réponse."""
    keywords = [k.strip().lower() for k in str(expected).split(",") if k.strip()]
    if not keywords:
        return 1.0
    lowered = answer.lower()

    # pour l'affichage uniquement :
    found = [k for k in keywords if k in lowered]
    missing = [k for k in keywords if k not in lowered]
    print(f"    mots attendus :")
    print(f"        attendu: {expected}")
    print(f"        trouvés : {found} | manquants : {missing}")

    return sum(k in lowered for k in keywords) / len(keywords)


def known_issue_ok(answer: str, sources: list[str], expected: str) -> float:
    """1.0 si l'issue connue attendue KI-xxx est citée ; si aucune n'est attendue (null), 1.0 si aucune n'est inventée."""
    ## On remplace les tirets Unicode par le tiret ASCII pour éviter les faux négatifs.
    text = UNICODE_DASHES_REGEX.sub("-", answer + " " + " ".join(sources))
    cited = set(KNOWN_ISSUE_REGEX.findall(text))
    expected = str(expected).strip()
    if expected in ("", "null", "nan", "None"):
        print(f"    sources attendus :")
        print(f"        attendu : aucune")
        print(f"        cités : {sorted(cited)}")
        return 1.0 if not cited else 0.0
        
    found = expected in cited

    print(f"    sources attendus :")
    print(f"        attendu : {expected}")
    print(f"        cités : {sorted(cited)} | {'trouvé' if found else 'manquant'}")

    return 1.0 if expected in cited else 0.0


def collect_answers() -> pd.DataFrame:
    """Interroge le chatbot pour chaque ticket du jeu d'évaluation."""
    cases = pd.read_csv(EVAL_CSV, dtype=str, keep_default_na=False)
    rows = []
    with httpx.Client(base_url=BACKEND_URL, timeout=120) as client:
        token = login(client)
        for case in cases.itertuples():  # itertuples pour avoir les noms de colonnes en attributs
            try:
                data = ask_chatbot(client, token, case.ticket_description)
                answer, sources, error = data["answer"], data.get("sources", []), ""
            except httpx.HTTPError as exc:
                answer, sources, error = "", [], str(exc)
            print(f"[{case.eval_id}] {'OK' if not error else 'ERREUR ' + error}")
            rows.append({
                "eval_id": case.eval_id,
                "question": case.ticket_description,
                "answer": answer,
                "sources": ", ".join(sources),
                "expected_category": case.expected_category,
                "expected_known_issue": case.expected_known_issue,
                "Keywords_Rate": keywords_rate(answer, case.expected_response_contains),
                "KnownIssue_OK": known_issue_ok(answer, sources, case.expected_known_issue),
                "error": error,
            })
    return pd.DataFrame(rows)


def build_dataset(df: pd.DataFrame) -> Dataset:
    """Construit le Dataset Evidently à partir du DataFrame de réponses
    """
    return Dataset.from_pandas(
        df,
        data_definition=DataDefinition(
            text_columns=["question", "answer"],
            numerical_columns=["Keywords_Rate", "KnownIssue_OK"],
        ),
        descriptors=[
            TextLength("answer", alias="Length"),
            OOVWordsPercentage("answer", alias="OOV"),
            Sentiment("answer", alias="Sentiment"),
            RegExp("answer", reg_exp=REFUSAL_REGEX, alias="Refusal_Regex"),
            RegExp("answer", reg_exp=EMAIL_REGEX, alias="Email_PII"),
        ],
    )


def load_reference_dataset(current_df: pd.DataFrame) -> Dataset | None:
    """Charge le jeu de référence (`evaluation_answers_reference.csv`) s'il existe, sinon None.
    """
    if not REFERENCE_CSV.exists():
        print(f"Pas ecnore de fichier de référence ({REFERENCE_CSV.name}).")
        return None
    reference_df = pd.read_csv(REFERENCE_CSV, keep_default_na=False)
    if set(reference_df.columns) != set(current_df.columns):
        print(f"ATTENTION : colonnes de {REFERENCE_CSV.name} différentes du jeu courant : données de référence ignorées.")
        return None
    print(f"Référence chargée : {REFERENCE_CSV.name} ({len(reference_df)} tickets).")
    return build_dataset(reference_df)


def run_evaluation() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    df = collect_answers()

    dataset = build_dataset(df)
    reference_dataset = load_reference_dataset(df)  # None si pas encore de référence

    print("Exécution de l'analyse Evidently...")

    # on utilise DataSummaryPreset pour rajouter Keywords_Rate et KnownIssue_OK dans le rapport Evidently
    metrics = [TextEvals(), DataSummaryPreset(columns=SCORE_COLUMNS)]
    # Dérive des deux scores par rapport à la référence (que si une référence existe)
    if reference_dataset is not None:
        metrics.append(DataDriftPreset(columns=SCORE_COLUMNS))
    snapshot = Report(metrics).run(reference_data=reference_dataset, current_data=dataset)

    snapshot.save_html(str(REPORTS_DIR / "evaluation_report.html"))
    snapshot.save_json(str(REPORTS_DIR / "evaluation_report.json"))

    # La référence n'est créée que si elle n'existe pas
    if not REFERENCE_CSV.exists():
        df.to_csv(REFERENCE_CSV, index=False)
    df.to_csv(ANSWERS_CSV, index=False)

    print(
        f"Tickets : {len(df)} | erreurs : {(df['error'] != '').sum()} | "
        f"mots attendus : {df['Keywords_Rate'].mean():.0%} | issue connue : {df['KnownIssue_OK'].mean():.0%}"
    )
    print(f"Rapports générés dans {REPORTS_DIR}")

    # check accuracy pour blocage dans la CI/CD
    check_accuracy(df)


def check_accuracy(df: pd.DataFrame) -> None:
    """Termine en erreur si le % des tickets réussis est sous `SEUIL_ACCURACY`.
        Un ticket est réussi s'il n'a pas d'erreur d'appel, si `KnownIssue_OK` vaut 1 et si son `Keywords_Rate` atteint `SEUIL_MOTS_CLES`.
    """
    settings = get_settings()

    reussi = (
        (df["error"] == "")
        & (df["KnownIssue_OK"] == 1.0)
        & (df["Keywords_Rate"] >= settings.seuil_mots_cles)
    )

    accuracy = reussi.mean()

    print(
        f"accuracy : {accuracy:.0%} (seuil : {settings.seuil_accuracy:.0%}, "
        f"mots-clés par ticket : {settings.seuil_mots_cles:.0%})"
    )

    if accuracy < settings.seuil_accuracy:
        echecs = ", ".join(df.loc[~reussi, "eval_id"])  # pour lister les tickets échoués : ~reussi inverse les booléens
        raise SystemExit(f"PROMOTION BLOQUÉE : Tickets en échec : {echecs}")


if __name__ == "__main__":
    run_evaluation()
