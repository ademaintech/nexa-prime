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
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import httpx
from forecasting_tools import MetaculusQuestion

import reglages

logger = logging.getLogger(__name__)

DELAI = 15  # secondes par requête
ENTETES = {"User-Agent": "Mozilla/5.0 (forecasting research bot)"}
MAX_SYMBOLES = 3
MAX_SERIES = 3
MAX_MARCHES = 6
MIN_FENETRES = 60  # fenêtres historiques minimales pour un calcul direct
VOLUME_MIN_MARCHE = 5000

CONSIGNE_PLAN = """You help a forecaster gather hard data. Read the question and answer with JSON only:
{{"symbols": [...], "pairs": [...], "fred_series": [...], "start_date": "", "target_date": "", "market_search": "..."}}
- "symbols": Yahoo Finance tickers whose price history matters (stocks like "NVDA", indices like "^GSPC", "^IXIC", "^VIX", crypto like "BTC-USD", currencies like "EURUSD=X" or "TRY=X", futures like "CL=F", "GC=F"). At most 3. Empty if prices do not matter.
- "pairs": when the question compares two assets (e.g. the return of NVDA minus the return of MSFT), the pair as a list of two tickers in the order of the question, e.g. "pairs": [["NVDA", "MSFT"]]. At most 2 pairs. Empty otherwise.
- "start_date", "target_date": the dates (YYYY-MM-DD) the measured quantity starts from and ends at, read from the question (e.g. "close on 2027-01-04"). Empty if not stated.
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


@dataclass
class Plan:
    symboles: list[str]
    paires: list[tuple[str, str]]
    series: list[str]
    recherche: str
    debut: date | None = None
    fin: date | None = None


def _date_ou_rien(valeur) -> date | None:
    try:
        return date.fromisoformat(str(valeur)[:10])
    except ValueError:
        return None


def lire_le_plan(texte: str) -> Plan:
    plan = _premier_json(texte)
    motif = r"[\^A-Za-z0-9.=\-]{1,20}"

    def liste(cle, maximum):
        valeurs = plan.get(cle) or []
        if not isinstance(valeurs, list):
            return []
        propres = [
            v.strip()
            for v in valeurs
            if isinstance(v, str) and re.fullmatch(motif, v.strip())
        ]
        return propres[:maximum]

    recherche = plan.get("market_search") or ""
    recherche = recherche.strip()[:80] if isinstance(recherche, str) else ""
    paires = []
    for p in plan.get("pairs") or [] if isinstance(plan.get("pairs"), list) else []:
        if (
            isinstance(p, list) and len(p) == 2
            and all(isinstance(x, str) and re.fullmatch(motif, x.strip()) for x in p)
        ):
            paires.append((p[0].strip(), p[1].strip()))
    return Plan(
        symboles=liste("symbols", MAX_SYMBOLES),
        paires=paires[:2],
        series=liste("fred_series", MAX_SERIES),
        recherche=recherche,
        debut=_date_ou_rien(plan.get("start_date") or ""),
        fin=_date_ou_rien(plan.get("target_date") or ""),
    )


def _date_de_fin(question: MetaculusQuestion) -> date | None:
    fin = question.scheduled_resolution_time or question.close_time
    return fin.date() if fin else None


############################## Calendrier ##############################

# Jours fériés de la Bourse de New York (NYSE et Nasdaq), source : calendrier
# officiel des marchés. Fin décembre 2026, dix jours ouvrés ne font que huit
# séances : 252/365 serait faux juste quand ça compte.
FERIES_NYSE = {
    date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3),
    date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7),
    date(2026, 11, 26), date(2026, 12, 25),
    date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26),
    date(2027, 5, 31), date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6),
    date(2027, 11, 25), date(2027, 12, 24),
}


def seances_entre(apres: date, jusqu_a: date, crypto: bool = False) -> int:
    """Nombre de séances après « apres », jusqu'à « jusqu_a » inclus."""
    n, jour = 0, apres + timedelta(days=1)
    while jour <= jusqu_a:
        if crypto or (jour.weekday() < 5 and jour not in FERIES_NYSE):
            n += 1
        jour += timedelta(days=1)
    return n


def quantiles(valeurs: list[float], ps=(5, 10, 25, 50, 75, 90, 95)) -> dict[int, float]:
    tri = sorted(valeurs)
    sortie = {}
    for p in ps:
        x = (len(tri) - 1) * p / 100
        bas = math.floor(x)
        haut = min(bas + 1, len(tri) - 1)
        sortie[p] = tri[bas] + (tri[haut] - tri[bas]) * (x - bas)
    return sortie


def _texte_quantiles(q: dict[int, float], unite: str = "") -> str:
    return ", ".join(f"p{p} {v:,.4g}{unite}" for p, v in q.items())


############################## Bourse ##############################


@dataclass
class Serie:
    symbole: str
    dates: list[date]
    cloture: list[float]
    haut: list[float]
    bas: list[float]

    @property
    def crypto(self) -> bool:
        return self.symbole.endswith("-USD")

    def cloture_au(self, jour: date) -> float | None:
        """Dernière clôture à cette date ou avant."""
        avant = [c for d, c in zip(self.dates, self.cloture) if d <= jour]
        return avant[-1] if avant else None


def serie_yahoo(symbole: str, resultat: dict) -> Serie | None:
    cotes = resultat["indicators"]["quote"][0]
    lignes = [
        (datetime.fromtimestamp(t, timezone.utc).date(), c, h, b)
        for t, c, h, b in zip(
            resultat["timestamp"], cotes["close"], cotes.get("high") or cotes["close"],
            cotes.get("low") or cotes["close"],
        )
        if c and c > 0
    ]
    if len(lignes) < 60:
        return None
    d, c, h, b = zip(*lignes)
    return Serie(symbole, list(d), list(c), [x or y for x, y in zip(h, c)], [x or y for x, y in zip(b, c)])


def _regime(rendements: list[float]) -> float:
    """Volatilité récente / volatilité sur toute la période, bornée : la
    dispersion historique est remise à l'échelle du régime actuel."""
    tout = statistics.pstdev(rendements)
    if tout == 0:
        return 1.0
    return min(max(statistics.pstdev(rendements[-60:]) / tout, 0.7), 2.0)


def fenetres(logs: list[float], h: int) -> list[float]:
    """Variations sur h séances, sur chaque fenêtre historique, sans tendance."""
    variations = [logs[i + h] - logs[i] for i in range(len(logs) - h)]
    if not variations:
        return []
    moyenne = statistics.fmean(variations)
    return [v - moyenne for v in variations]


def resume_des_cours(serie: Serie, fin: date | None, debut: date | None = None) -> str:
    c = serie.cloture
    rendements = [math.log(b / a) for a, b in zip(c, c[1:])]
    dernier, jour = c[-1], serie.dates[-1]
    lignes = [
        f"### {serie.symbole}",
        f"Last close {dernier:,.4g} on {jour:%Y-%m-%d}. 12-month range "
        f"{min(c[-252:]):,.4g} to {max(c[-252:]):,.4g}. Close 1 month earlier "
        f"{c[-22]:,.4g}. Daily volatility {statistics.pstdev(rendements[-60:]):.2%} "
        f"(last 60 sessions), {statistics.pstdev(rendements[-252:]):.2%} (12 months).",
    ]
    if fin is None or fin <= jour:
        return "\n".join(lignes)
    h = seances_entre(jour, fin, serie.crypto)
    if h < 1 or len(c) - h < MIN_FENETRES:
        # Horizon trop long pour l'historique : pas de calcul plutôt qu'un faux.
        return "\n".join(lignes)
    k = _regime(rendements)
    logs = [math.log(x) for x in c]
    finales = [dernier * math.exp(k * v) for v in fenetres(logs, h)]
    # Plus haut et plus bas des séances à venir, fenêtre par fenêtre.
    hauts, bas = [], []
    for i in range(len(c) - h):
        hauts.append(dernier * math.exp(k * math.log(max(serie.haut[i + 1 : i + h + 1]) / c[i])))
        bas.append(dernier * math.exp(k * math.log(min(serie.bas[i + 1 : i + h + 1]) / c[i])))
    deja = ""
    if debut and debut <= jour:
        # Déjà atteints depuis le début de la période : donnés à part, le modèle
        # les combine seulement si la question porte sur le plus haut ou le plus bas.
        h_deja = [x for d, x in zip(serie.dates, serie.haut) if d > debut]
        b_deja = [x for d, x in zip(serie.dates, serie.bas) if d > debut]
        if h_deja:
            deja = (
                f" Already reached since {debut:%Y-%m-%d}: high {max(h_deja):,.4g}, "
                f"low {min(b_deja):,.4g}."
            )
    if debut and debut > jour:
        # Période qui commence dans le futur : son rendement ne dépend que des
        # séances entre son début et sa fin, pas de celles d'ici là.
        h_periode = seances_entre(debut, fin, serie.crypto)
        if 1 <= h_periode and len(c) - h_periode >= MIN_FENETRES:
            rendements_periode = [100 * (math.exp(k * v) - 1) for v in fenetres(logs, h_periode)]
            deja += (
                f" Return from the {debut:%Y-%m-%d} close to {fin:%Y-%m-%d} "
                f"({h_periode} sessions, window starts in the future): "
                f"{_texte_quantiles(quantiles(rendements_periode), '%')}."
            )
    lignes.append(
        f"Direct calculation for {fin:%Y-%m-%d}: {h} trading sessions left (exchange "
        f"holidays counted), from every historical {h}-session window over 2 years, "
        f"rescaled to recent volatility (x{k:.2f}), no drift.{deja}\n"
        f"- Close on {fin:%Y-%m-%d}: {_texte_quantiles(quantiles(finales))}\n"
        f"- Highest intraday high of the coming sessions: {_texte_quantiles(quantiles(hauts))}\n"
        f"- Lowest intraday low of the coming sessions: {_texte_quantiles(quantiles(bas))}"
    )
    return "\n".join(lignes)


def resume_paire(a: Serie, b: Serie, fin: date | None, debut: date | None) -> str:
    """Écart de rendement A − B en points de pourcentage, fenêtres appariées."""
    communes = sorted(set(a.dates) & set(b.dates))
    if len(communes) < 60 or fin is None:
        return ""
    ca = dict(zip(a.dates, a.cloture))
    cb = dict(zip(b.dates, b.cloture))
    la = [math.log(ca[d]) for d in communes]
    lb = [math.log(cb[d]) for d in communes]
    jour = communes[-1]
    if fin <= jour:
        return ""
    futur = bool(debut and debut > jour)
    # Période future : seules ses propres séances comptent, rien n'est réalisé.
    h = seances_entre(debut, fin) if futur else seances_entre(jour, fin)
    if h < 1 or len(communes) - h < MIN_FENETRES:
        return ""
    depart = debut if debut and not futur else jour
    a0, b0 = a.cloture_au(depart), b.cloture_au(depart)
    if not a0 or not b0:
        return ""
    deja_a, deja_b = (1.0, 1.0) if futur else (ca[jour] / a0, cb[jour] / b0)
    ecarts_jour = [(la[i + 1] - la[i]) - (lb[i + 1] - lb[i]) for i in range(len(la) - 1)]
    k = _regime(ecarts_jour)
    va, vb = fenetres(la, h), fenetres(lb, h)
    valeurs = [
        100 * (deja_a * math.exp(k * x) - deja_b * math.exp(k * y)) for x, y in zip(va, vb)
    ]
    if futur:
        sur = f"from the {debut:%Y-%m-%d} close (window starts in the future)"
    elif depart != jour:
        sur = f"since the {depart:%Y-%m-%d} close"
    else:
        sur = f"from the {jour:%Y-%m-%d} close"
    texte_deja = (
        f" Already realised {sur}: {a.symbole} {100 * (deja_a - 1):+.2f}%, "
        f"{b.symbole} {100 * (deja_b - 1):+.2f}%." if depart != jour and not futur else ""
    )
    return (
        f"### Return of {a.symbole} minus return of {b.symbole}, {sur} to "
        f"{fin:%Y-%m-%d}, in percentage points\n"
        f"Direct calculation: {h} sessions left, paired historical windows (keeps how "
        f"the two move together), rescaled to the recent regime (x{k:.2f}), no drift."
        f"{texte_deja}\n{_texte_quantiles(quantiles(valeurs), ' pp')}\n"
        "If the question defines the spread differently (log returns, other start "
        "or end, dividends), adjust."
    )


async def yahoo(client: httpx.AsyncClient, symbole: str) -> Serie | None:
    reponse = await client.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbole}",
        params={"range": "2y", "interval": "1d"},
    )
    reponse.raise_for_status()
    return serie_yahoo(symbole, reponse.json()["chart"]["result"][0])


############################ Économie ############################


def lire_fred(texte_csv: str) -> list[tuple[date, float]]:
    valeurs = []
    for ligne in list(csv.reader(io.StringIO(texte_csv)))[1:]:
        if len(ligne) >= 2:
            try:
                valeurs.append((date.fromisoformat(ligne[0][:10]), float(ligne[1])))
            except ValueError:
                continue  # « . » = valeur manquante
    return valeurs


def ecarts_successifs(valeurs: list[float], n: int = 24) -> list[float]:
    """Les n dernières variations d'une observation à la suivante."""
    fenetre = valeurs[-(n + 1):]
    return [b - a for a, b in zip(fenetre, fenetre[1:])]


def resume_fred(serie: str, texte_csv: str, fin: date | None = None) -> str:
    valeurs = lire_fred(texte_csv)
    if len(valeurs) < 3:
        return ""
    derniers = valeurs[-13:]
    ecarts = ecarts_successifs([v for _, v in valeurs])
    texte = ", ".join(f"{d:%Y-%m-%d} {v:g}" for d, v in derniers)
    lignes = [
        f"### FRED {serie}",
        f"Latest observations: {texte}.",
        f"Typical change between observations (std. dev., last {len(ecarts)}): "
        f"{statistics.pstdev(ecarts):.3g}.",
    ]
    dernier_jour, dernier = valeurs[-1]
    if fin and fin > dernier_jour and len(valeurs) >= 40:
        pas = statistics.median(
            (b[0] - a[0]).days for a, b in zip(valeurs[-30:], valeurs[-29:])
        )
        if pas <= 3:  # quotidienne, jours ouvrés
            n = seances_entre(dernier_jour, fin)
            historique = [v for _, v in valeurs[-760:]]
        else:
            n = int((fin - dernier_jour).days // pas)
            historique = [v for _, v in valeurs[-(int(3650 // pas) + 1):]]
        # Horizon trop long pour l'historique : pas de calcul plutôt qu'un faux.
        variations = (
            [historique[i + n] - historique[i] for i in range(len(historique) - n)]
            if 1 <= n <= len(historique) // 4 else []
        )
        if len(variations) >= 20:
            niveaux = [dernier + v for v in variations]
            lignes.append(
                f"Direct calculation for {fin:%Y-%m-%d} ({n} more observations), from "
                f"historical changes over the same horizon: "
                f"{_texte_quantiles(quantiles(niveaux))}. Check the unit, the last "
                "published day and rounding against the resolution source."
            )
    return "\n".join(lignes)


async def fred(client: httpx.AsyncClient, serie: str, fin: date | None) -> str:
    reponse = await client.get(
        "https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": serie}
    )
    reponse.raise_for_status()
    return resume_fred(serie, reponse.text, fin)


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
            if volume < VOLUME_MIN_MARCHE:
                continue  # quelques centaines de dollars : la cote ne veut rien dire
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
        "First form your own estimate from the evidence. Then classify each market: "
        "EQUIVALENT (same event, same direction, same threshold, same deadline and "
        "time zone, same resolution source), NEIGHBOUR (related but differs in one of "
        "these) or UNRELATED. Only an EQUIVALENT market with large volume is a strong "
        "anchor: then stay close to its price unless you have specific evidence it "
        "is wrong. A NEIGHBOUR only bounds or informs your estimate (e.g. a longer "
        "deadline gives an upper bound). Thin markets are unreliable.\n" + "\n".join(t for _, t in marches[:MAX_MARCHES])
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
    plan = lire_le_plan(reponse)
    if not reglages.COTES_DES_MARCHES:
        plan.recherche = ""
    symboles = list(dict.fromkeys(plan.symboles + [x for p in plan.paires for x in p]))
    if not (symboles or plan.series or plan.recherche):
        return ""
    fin = plan.fin or _date_de_fin(question)

    async def avec(client):
        series_cours = await asyncio.gather(
            *[yahoo(client, s) for s in symboles], return_exceptions=True
        )
        par_symbole = {
            s: r for s, r in zip(symboles, series_cours) if isinstance(r, Serie)
        }
        resultats = [r for r in series_cours if isinstance(r, BaseException)]

        def sans_echec(fonction, *args):
            # Un calcul impossible n'emporte pas les autres sources.
            try:
                return fonction(*args)
            except Exception as erreur:  # noqa: BLE001
                return erreur

        for s in plan.symboles:
            if s in par_symbole:
                resultats.append(sans_echec(resume_des_cours, par_symbole[s], fin, plan.debut))
        for a, b in plan.paires:
            if a in par_symbole and b in par_symbole:
                resultats.append(
                    sans_echec(resume_paire, par_symbole[a], par_symbole[b], fin, plan.debut)
                )
        resultats += await asyncio.gather(
            *[fred(client, s, fin) for s in plan.series]
            + ([polymarket(client, plan.recherche)] if plan.recherche else []),
            return_exceptions=True,
        )
        return resultats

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
