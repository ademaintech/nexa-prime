"""
Données chiffrées rassemblées automatiquement pour chaque question.

Les meilleurs bots ne laissent pas le modèle deviner ce qui se calcule :
  - Bourse, indices, crypto, devises, matières premières : cours des 12
    derniers mois (Yahoo Finance) et fourchette statistique à la date de
    résolution, tirée de la volatilité réelle ;
  - Chiffres économiques : historique officiel (FRED, Réserve fédérale de
    Saint-Louis, sans clé) ;
  - Marchés de prédiction : cotes Polymarket des marchés qui ressemblent à la
    question. Le modèle juge lui-même si c'est vraiment la même question.

Un petit modèle (l'assistant) choisit d'abord quoi chercher. Tout est borné
dans le temps et ne fait jamais échouer une prévision : en cas de souci, la
section est simplement absente. Aucune clé ni aucun compte n'est nécessaire.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import math
import re
import statistics
from datetime import datetime, timezone

import httpx
from forecasting_tools import MetaculusQuestion

import reglages

logger = logging.getLogger(__name__)

DELAI = 15  # secondes par requête
ENTETES = {"User-Agent": "Mozilla/5.0 (forecasting research bot)"}
MAX_SYMBOLES = 3
MAX_SERIES = 3
MAX_MARCHES = 6

CONSIGNE_PLAN = """You help a forecaster gather hard data. Read the question and answer with JSON only:
{{"symbols": [...], "fred_series": [...], "market_search": "..."}}
- "symbols": Yahoo Finance tickers whose price history matters (stocks like "NVDA", indices like "^GSPC", "^IXIC", "^VIX", crypto like "BTC-USD", currencies like "EURUSD=X" or "TRY=X", futures like "CL=F", "GC=F"). At most 3. Empty if prices do not matter.
- "fred_series": FRED series ids for official economic data the question depends on (e.g. "UNRATE", "CPIAUCSL", "PAYEMS", "FEDFUNDS", "DGS10", "UMCSENT"). Only ids you are sure exist. At most 3. Empty if none.
- "market_search": 2 to 6 keywords to look for the same event on Polymarket. Empty if a prediction market on it is unlikely.

Question: {titre}
Resolution criteria: {criteres}
"""


def _premier_json(texte: str) -> dict:
    trouve = re.search(r"\{.*\}", texte or "", re.S)
    if not trouve:
        return {}
    try:
        plan = json.loads(trouve.group(0))
    except json.JSONDecodeError:
        return {}
    return plan if isinstance(plan, dict) else {}


def lire_le_plan(texte: str) -> tuple[list[str], list[str], str]:
    plan = _premier_json(texte)

    def liste(cle, maximum):
        valeurs = plan.get(cle) or []
        if not isinstance(valeurs, list):
            return []
        propres = [
            v.strip()
            for v in valeurs
            if isinstance(v, str) and re.fullmatch(r"[\^A-Za-z0-9.=\-]{1,20}", v.strip())
        ]
        return propres[:maximum]

    recherche = plan.get("market_search") or ""
    recherche = recherche.strip()[:80] if isinstance(recherche, str) else ""
    return liste("symbols", MAX_SYMBOLES), liste("fred_series", MAX_SERIES), recherche


############################## Bourse ##############################


def _jours_restants(question: MetaculusQuestion, maintenant: datetime) -> float | None:
    fin = question.scheduled_resolution_time or question.close_time
    if fin is None:
        return None
    if fin.tzinfo is None:
        fin = fin.replace(tzinfo=timezone.utc)
    return max((fin - maintenant).total_seconds() / 86400, 0.0)


def resume_des_cours(
    symbole: str, dates: list[datetime], cours: list[float], jours: float | None
) -> str:
    """Dernier cours, extrêmes, volatilité et fourchette à la date de résolution."""
    points = [(d, c) for d, c in zip(dates, cours) if c is not None and c > 0]
    if len(points) < 30:
        return ""
    dates, cours = zip(*points)
    rendements = [math.log(b / a) for a, b in zip(cours, cours[1:])]
    vol_60 = statistics.pstdev(rendements[-60:])
    vol_an = statistics.pstdev(rendements)
    crypto = symbole.endswith("-USD")
    seances_par_jour = 1.0 if crypto else 252 / 365
    dernier = cours[-1]
    lignes = [
        f"### {symbole}",
        f"Last close {dernier:,.4g} on {dates[-1]:%Y-%m-%d}. "
        f"12-month range {min(cours):,.4g} to {max(cours):,.4g}. "
        f"Close 1 month earlier {cours[max(-22, -len(cours))]:,.4g}.",
        f"Daily volatility: {vol_60:.2%} (last 60 sessions), {vol_an:.2%} (12 months).",
    ]
    if jours:
        # Marche aléatoire sur le logarithme du cours, sans tendance. On prend la
        # plus forte des deux volatilités et on élargit de 20 % : les queues
        # réelles sont plus épaisses qu'une loi normale.
        sigma = max(vol_60, vol_an) * 1.2 * math.sqrt(max(jours * seances_par_jour, 1))
        z = {5: -1.645, 10: -1.2816, 25: -0.6745, 50: 0.0, 75: 0.6745, 90: 1.2816, 95: 1.645}
        fourchette = ", ".join(
            f"p{p} {dernier * math.exp(sigma * v):,.4g}" for p, v in z.items()
        )
        lignes.append(
            f"Statistical range at resolution, in {jours:.0f} days (random walk, no "
            f"drift, volatility widened 20%): {fourchette}. A starting point to adjust "
            "with news, scheduled events (earnings, central banks) and fat tails."
        )
    return "\n".join(lignes)


async def cours(client: httpx.AsyncClient, symbole: str, jours: float | None) -> str:
    reponse = await client.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbole}",
        params={"range": "1y", "interval": "1d"},
    )
    reponse.raise_for_status()
    resultat = reponse.json()["chart"]["result"][0]
    dates = [datetime.fromtimestamp(t, timezone.utc) for t in resultat["timestamp"]]
    fermetures = resultat["indicators"]["quote"][0]["close"]
    return resume_des_cours(symbole, dates, fermetures, jours)


############################ Économie ############################


def resume_fred(serie: str, texte_csv: str) -> str:
    lignes = list(csv.reader(io.StringIO(texte_csv)))
    valeurs = []
    for ligne in lignes[1:]:
        if len(ligne) >= 2:
            try:
                valeurs.append((ligne[0], float(ligne[1])))
            except ValueError:
                continue  # « . » = valeur manquante
    if len(valeurs) < 3:
        return ""
    derniers = valeurs[-13:]
    ecarts = [b[1] - a[1] for a, b in zip(valeurs[-25:], valeurs[-24:])]
    texte = ", ".join(f"{d} {v:g}" for d, v in derniers)
    return (
        f"### FRED {serie}\nLatest observations: {texte}.\n"
        f"Typical change between observations (std. dev., last 24): "
        f"{statistics.pstdev(ecarts):.3g}."
    )


async def fred(client: httpx.AsyncClient, serie: str) -> str:
    reponse = await client.get(
        "https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": serie}
    )
    reponse.raise_for_status()
    return resume_fred(serie, reponse.text)


####################### Marchés de prédiction #######################


def _liste(valeur):
    if isinstance(valeur, str):
        try:
            valeur = json.loads(valeur)
        except json.JSONDecodeError:
            return []
    return valeur if isinstance(valeur, list) else []


def _pct(p: float) -> str:
    # 0,4 % n'est pas 0 % : une décimale près des extrêmes.
    return f"{p:.1%}" if p < 0.05 or p > 0.95 else f"{p:.0%}"


def resume_polymarket(donnees: dict) -> str:
    marches = []
    for evenement in donnees.get("events") or []:
        for marche in evenement.get("markets") or []:
            if marche.get("closed") or not marche.get("active", True):
                continue
            issues, prix = _liste(marche.get("outcomes")), _liste(marche.get("outcomePrices"))
            if not issues or len(issues) != len(prix):
                continue
            volume = float(marche.get("volumeNum") or marche.get("volume") or 0)
            cotes = ", ".join(f"{i} {_pct(float(p))}" for i, p in zip(issues, prix))
            fin = (marche.get("endDate") or "")[:10]
            marches.append(
                (volume, f"- \"{marche.get('question', '')}\": {cotes} "
                         f"(ends {fin or '?'}, volume ${volume:,.0f})")
            )
    if not marches:
        return ""
    marches.sort(key=lambda m: -m[0])
    return (
        "### Polymarket markets found by keyword search\n"
        "Use a price only if the market asks the same thing with the same deadline "
        "and threshold; otherwise say how it differs. Thin markets (low volume) "
        "are unreliable.\n" + "\n".join(t for _, t in marches[:MAX_MARCHES])
    )


async def polymarket(client: httpx.AsyncClient, recherche: str) -> str:
    reponse = await client.get(
        "https://gamma-api.polymarket.com/public-search",
        params={"q": recherche, "limit_per_type": 8, "events_status": "active"},
    )
    reponse.raise_for_status()
    return resume_polymarket(reponse.json())


############################# Ensemble #############################


async def rassembler(
    question: MetaculusQuestion, assistant, client: httpx.AsyncClient | None = None
) -> str:
    """Section « données » pour la recherche, ou "" si rien d'utile."""
    try:
        reponse = await assistant.invoke(
            CONSIGNE_PLAN.format(
                titre=question.question_text,
                criteres=(question.resolution_criteria or "")[:1500],
            )
        )
    except Exception as erreur:  # noqa: BLE001
        logger.warning(f"Données : plan en échec : {type(erreur).__name__}")
        return ""
    symboles, series, recherche = lire_le_plan(reponse)
    if not reglages.COTES_DES_MARCHES:
        recherche = ""
    if not (symboles or series or recherche):
        return ""
    jours = _jours_restants(question, datetime.now(timezone.utc))

    async def avec(client):
        taches = (
            [cours(client, s, jours) for s in symboles]
            + [fred(client, s) for s in series]
            + ([polymarket(client, recherche)] if recherche else [])
        )
        return await asyncio.gather(*taches, return_exceptions=True)

    if client is None:
        async with httpx.AsyncClient(
            timeout=DELAI, headers=ENTETES, follow_redirects=True
        ) as nouveau:
            resultats = await avec(nouveau)
    else:
        resultats = await avec(client)
    morceaux = []
    for resultat in resultats:
        if isinstance(resultat, BaseException):
            logger.warning(f"Données : source en échec : {type(resultat).__name__}")
        elif resultat:
            morceaux.append(resultat)
    if not morceaux:
        return ""
    return "## Hard data (fetched automatically today)\n" + "\n\n".join(morceaux)
