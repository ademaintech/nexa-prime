"""
Relève (gratuit) les questions RÉSOLUES du tournoi et les questions publiques
résolues, avec ce que Metaculus montre de la foule, et vérifie que les sources
datées (archives) répondent. N'écrit rien sur Metaculus, n'appelle aucune IA.
"""
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import requests
from forecasting_tools import MetaculusClient
from forecasting_tools.helpers.metaculus_client import ApiFilter

SORTIE = Path("banc-donnees/passe")
APRES = datetime(2026, 9, 1, tzinfo=timezone.utc)
CHAMPS = (
    "id", "title", "type", "description", "resolution_criteria", "fine_print",
    "options", "scaling", "unit", "open_time", "scheduled_close_time",
    "actual_close_time", "scheduled_resolve_time", "actual_resolve_time",
    "resolution", "status", "label", "group_variable", "open_lower_bound",
    "open_upper_bound", "inbound_outcome_count", "cp_reveal_time", "question_weight",
)


def relever():
    client = MetaculusClient()
    lignes = []
    for tournoi in (MetaculusClient.CURRENT_AI_COMPETITION_ID, None):
        filtre = ApiFilter(
            allowed_tournaments=[tournoi] if tournoi else None,
            allowed_statuses=["resolved"],
            allowed_types=["binary", "multiple_choice", "numeric", "discrete", "date"],
            group_question_mode="unpack_subquestions",
            open_time_gt=APRES,
        )
        lot = asyncio.run(client.get_questions_matching_filter(
            filtre, num_questions=400, error_if_question_target_missed=False))
        foule = 0
        for q in lot:
            j = q.api_json.get("question") or {}
            agr = j.get("aggregations") or {}
            derniers = {k: (v or {}).get("latest") for k, v in agr.items() if (v or {}).get("latest")}
            foule += bool(derniers)
            lignes.append({
                "tournoi": tournoi or "public", "post": q.id_of_post, "url": q.page_url,
                "classe": type(q).__name__, "deja_prevue": bool(q.already_forecasted),
                "question": {k: j.get(k) for k in CHAMPS}, "foule": derniers,
                "json": q.to_json() | {"api_json": {}},
            })
        print(tournoi, len(lot), "questions ; foule visible :", foule)
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / "resolues.json").write_text(
        json.dumps(lignes, ensure_ascii=False, default=str), encoding="utf-8")


def sonder():
    ua = {"User-Agent": "Mozilla/5.0 (forecasting research bot)"}
    for nom, url, p in [
        ("google news", "https://news.google.com/rss/search",
         {"q": "Federal Reserve after:2026-10-01 before:2026-10-15", "hl": "en-US", "gl": "US", "ceid": "US:en"}),
        ("gdelt", "https://api.gdeltproject.org/api/v2/doc/doc",
         {"query": "\"Federal Reserve\" sourcelang:english", "mode": "artlist", "format": "json",
          "maxrecords": 20, "startdatetime": "20261001000000", "enddatetime": "20261015000000"}),
        ("wayback", "https://archive.org/wayback/available",
         {"url": "https://www.bls.gov/news.release/empsit.nr0.htm", "timestamp": "20261015"}),
        ("wayback cdx", "https://web.archive.org/cdx/search/cdx",
         {"url": "aaii.com/sentimentsurvey", "to": "20261015", "limit": "-3", "output": "json"}),
        ("wikipedia", "https://en.wikipedia.org/w/api.php",
         {"action": "query", "prop": "revisions", "titles": "Federal Reserve", "rvlimit": 1,
          "rvstart": "2026-10-15T00:00:00Z", "rvdir": "older", "rvprop": "timestamp|ids", "format": "json"}),
        ("fred daté", "https://fred.stlouisfed.org/graph/fredgraph.csv",
         {"id": "ICSA", "vintage_date": "2026-10-15"}),
        ("yahoo", "https://query1.finance.yahoo.com/v8/finance/chart/NVDA", {"range": "2y", "interval": "1d"}),
    ]:
        try:
            r = requests.get(url, params=p, headers=ua, timeout=40)
            print(f"== {nom} : {r.status_code}, {len(r.text)} car.\n{r.text[:300]}\n...{r.text[-200:]}")
        except Exception as e:  # noqa: BLE001
            print(f"== {nom} : {type(e).__name__}")


relever()
sonder()
