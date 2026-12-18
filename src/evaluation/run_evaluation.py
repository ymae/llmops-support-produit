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
from evidently import DataDefinition, Dataset, Report
from evidently.descriptors import OOVWordsPercentage, RegExp, Sentiment, TextLength
from evidently.presets import TextEvals, DataSummaryPreset

ROOT = Path(__file__).resolve().parents[2]
EVAL_CSV = ROOT / "donnees" / "jeux_evaluation" / "eval_tickets.csv"
REPORTS_DIR = ROOT / "reports"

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


def run_evaluation() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    df = collect_answers()

    dataset = Dataset.from_pandas(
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

    print("Exécution de l'analyse Evidently...")
    #snapshot = Report([TextEvals()]).run(reference_data=None, current_data=dataset)

    # on utilise DataSummaryPreset pour rajouter Keywords_Rate et KnownIssue_OK dans le rapport Evidently
    snapshot = Report([TextEvals(),DataSummaryPreset(columns=["Keywords_Rate", "KnownIssue_OK"])]).run(reference_data=None, current_data=dataset)

    snapshot.save_html(str(REPORTS_DIR / "evaluation_report.html"))
    snapshot.save_json(str(REPORTS_DIR / "evaluation_report.json"))
    df.to_csv(REPORTS_DIR / "evaluation_answers.csv", index=False)

    print(
        f"Tickets : {len(df)} | erreurs : {(df['error'] != '').sum()} | "
        f"mots attendus : {df['Keywords_Rate'].mean():.0%} | issue connue : {df['KnownIssue_OK'].mean():.0%}"
    )
    print(f"Rapports générés dans {REPORTS_DIR}")


if __name__ == "__main__":
    run_evaluation()
