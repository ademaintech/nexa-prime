"""
Banc « en direct » : le bot prévoit des questions COURTES encore ouvertes, puis
on le note quand elles sont tranchées, quelques jours plus tard.

Metaculus cache les réponses aux comptes de bot. On prend donc des marchés
Polymarket oui/non qui se terminent dans 2 à 8 jours (hors sport et météo).
Rien n'est publié nulle part.

  python banc_vivant.py relever --nombre 10    choisit les marchés du jour (gratuit)
  python banc_vivant.py estimer --plafond 1    le bot les prévoit, recherche web comprise
  python banc_vivant.py trancher               relève les résultats (gratuit)
  python banc_vivant.py bilan                  score du bot contre le marché (gratuit)

Pour que la note veuille dire quelque chose, le bot ne voit pas la cote du
marché : ni dans ses données, ni dans sa recherche web. On compare ensuite son
score à celui de la cote du marché au même moment, la référence la plus dure.
Pour ménager le budget OpenRouter du tournoi, seul GPT estime (3 fois), payé
sur le budget OpenAI ; la recherche est celle du bot.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import random
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from forecasting_tools import BinaryQuestion, MonetaryCostManager

import budget as compteurs
import reglages
from banc import CRYPTO_RE, DOSSIER, EXCLUS_RE, POLYMARKET
from budget import lire_le_budget

FICHIER = DOSSIER / "vivant" / "questions.jsonl"
JOURS_MIN, JOURS_MAX = 2, 8
VOLUME_MIN = 20000
# En plus des exclusions du banc : comptes de tweets, gags de saison, matchs
# sans adversaire nommé (« Will England win? »). Rien de tel au tournoi.
EXCLUS_EN_PLUS = re.compile(
    r"tweets?|\bposts?\b.*\d+|Santa|^Will \w+( \w+)? win\?$|Up or Down",
    re.IGNORECASE,
)


def lire() -> list[dict]:
    if not FICHIER.exists():
        return []
    return [json.loads(l) for l in FICHIER.read_text(encoding="utf-8").splitlines() if l]


def ecrire(lignes: list[dict]) -> None:
    FICHIER.parent.mkdir(parents=True, exist_ok=True)
    FICHIER.write_text(
        "".join(json.dumps(l, ensure_ascii=False) + "\n" for l in lignes), encoding="utf-8"
    )


############################ Relever ############################


def candidat(m: dict, maintenant: datetime, deja: set) -> dict | None:
    """Un marché utilisable, ou None."""
    try:
        issues = json.loads(m.get("outcomes") or "[]")
        prix = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        fin = datetime.fromisoformat(m["endDate"].replace("Z", "+00:00"))
    except Exception:
        return None
    question = m.get("question", "")
    jours = (fin - maintenant).total_seconds() / 86400
    if (
        issues != ["Yes", "No"]
        or len(prix) != 2
        or not 0.03 <= prix[0] <= 0.97  # déjà joué d'avance : n'apprend rien
        or not JOURS_MIN <= jours <= JOURS_MAX
        or float(m.get("volumeNum") or m.get("volume") or 0) < VOLUME_MIN
        or EXCLUS_RE.search(question)
        or EXCLUS_EN_PLUS.search(question)
        or str(m.get("id")) in deja
    ):
        return None
    return {
        "id": str(m["id"]),
        "evenement": str((m.get("events") or [{}])[0].get("id") or m["id"]),
        "question": question,
        "criteres": m.get("description") or "",
        "fin": fin.isoformat(),
        "releve_le": maintenant.isoformat(),
        "cote_marche": prix[0],
        "volume": float(m.get("volumeNum") or m.get("volume") or 0),
        "crypto": bool(CRYPTO_RE.search(question)),
    }


def relever(nombre: int) -> list[dict]:
    import requests

    maintenant = datetime.now(timezone.utc)
    lignes = lire()
    deja = {l["id"] for l in lignes}
    params = {
        "closed": "false",
        "limit": 100,
        "end_date_min": (maintenant + timedelta(days=JOURS_MIN)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_date_max": (maintenant + timedelta(days=JOURS_MAX)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "volume_num_min": VOLUME_MIN,
    }
    trouves, curseur = [], None
    for _ in range(30):
        suite = {"after_cursor": curseur} if curseur else {}
        r = requests.get(POLYMARKET + "/keyset", params={**params, **suite}, timeout=60)
        r.raise_for_status()
        d = r.json()
        lot = (d.get("markets") or d.get("data") or []) if isinstance(d, dict) else d
        for m in lot:
            c = candidat(m, maintenant, deja)
            if c:
                trouves.append(c)
        curseur = d.get("next_cursor") if isinstance(d, dict) else None
        if not curseur or not lot:
            break
    # Un marché par événement, peu de crypto, tirage au hasard.
    random.Random(maintenant.strftime("%Y%m%d")).shuffle(trouves)
    gardes, evenements, crypto = [], set(), 0
    for c in trouves:
        if c["evenement"] in evenements or (c["crypto"] and crypto >= 2):
            continue
        evenements.add(c["evenement"])
        crypto += c["crypto"]
        gardes.append(c)
        if len(gardes) >= nombre:
            break
    print(f"{len(trouves)} marchés possibles, {len(gardes)} gardés.")
    ecrire(lignes + gardes)
    return gardes


############################ Estimer ############################


def en_question(l: dict) -> BinaryQuestion:
    numero = 2 * 10**9 + int(l["id"])
    return BinaryQuestion(
        question_text=l["question"],
        background_info="",
        resolution_criteria=l["criteres"],
        fine_print="",
        id_of_question=numero,
        id_of_post=numero,
        page_url=f"https://polymarket.com/market/{l['id']}",
        scheduled_resolution_time=datetime.fromisoformat(l["fin"]),
        close_time=datetime.fromisoformat(l["fin"]),
    )


async def estimer() -> None:
    # Le bot du tournoi, mais : GPT seul (3 estimations) et aucune cote de marché.
    reglages.ORDRE_DES_ESTIMATIONS = [1, 1, 1]
    reglages.COTES_DES_MARCHES = False
    from oracle import Oracle

    lignes = lire()
    demain = datetime.now(timezone.utc) + timedelta(days=1)
    a_faire = [
        l for l in lignes
        if "prevision" not in l and datetime.fromisoformat(l["fin"]) > demain
    ]
    print(f"{len(a_faire)} questions à prévoir.")
    if not a_faire:
        return
    bot = Oracle(publier=False)
    rapports = await bot.forecast_questions(
        [en_question(l) for l in a_faire], return_exceptions=True
    )
    for l, rapport in zip(a_faire, rapports):
        if isinstance(rapport, BaseException):
            l["erreur"] = f"{type(rapport).__name__}: {str(rapport)[:200]}"
            print(f"Échec : {l['question'][:70]} : {l['erreur']}")
        else:
            l["prevision"] = float(rapport.prediction)
            l["prevu_le"] = datetime.now(timezone.utc).isoformat()
            print(f"{l['prevision']:.0%} (marché {l['cote_marche']:.0%}) : {l['question'][:70]}")
    ecrire(lignes)


############################ Trancher ############################


def trancher() -> None:
    import requests

    lignes = lire()
    for l in lignes:
        if "resultat" in l or "prevision" not in l:
            continue
        if datetime.fromisoformat(l["fin"]) > datetime.now(timezone.utc):
            continue
        try:
            r = requests.get(f"{POLYMARKET}/{l['id']}", timeout=30)
            r.raise_for_status()
            m = r.json()
            prix = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        except Exception as erreur:
            print(f"{l['id']} : {type(erreur).__name__}")
            continue
        if m.get("closed") and sorted(prix) == [0.0, 1.0]:
            l["resultat"] = "yes" if prix[0] == 1.0 else "no"
    ecrire(lignes)
    print(f"{sum('resultat' in l for l in lignes)} questions tranchées en tout.")


############################# Bilan #############################


def points(p: float, oui: bool) -> float:
    """Score logarithmique façon Metaculus : 0 = hasard (50 %), plus = mieux."""
    p = min(max(p, 0.001), 0.999)
    return 100 * (1 + math.log2(p if oui else 1 - p))


def bilan() -> str:
    faites = [l for l in lire() if "resultat" in l and "prevision" in l]
    if not faites:
        return "Aucune question tranchée pour l'instant."
    n = len(faites)
    bot = sum(points(l["prevision"], l["resultat"] == "yes") for l in faites) / n
    marche = sum(points(l["cote_marche"], l["resultat"] == "yes") for l in faites) / n
    brier_bot = sum((l["prevision"] - (l["resultat"] == "yes")) ** 2 for l in faites) / n
    brier_marche = sum((l["cote_marche"] - (l["resultat"] == "yes")) ** 2 for l in faites) / n
    return (
        f"{n} questions tranchées. Points par question (0 = hasard) : bot {bot:+.1f}, "
        f"marché {marche:+.1f}. Brier (plus bas = mieux) : bot {brier_bot:.3f}, "
        f"marché {brier_marche:.3f}."
    )


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("etape", choices=["relever", "estimer", "trancher", "bilan"])
    analyseur.add_argument("--nombre", type=int, default=10)
    analyseur.add_argument("--plafond", type=float, default=1.0)
    a = analyseur.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    if a.etape == "relever":
        relever(a.nombre)
    elif a.etape == "trancher":
        trancher()
    elif a.etape == "bilan":
        print(bilan())
    else:
        budget = lire_le_budget()
        compteurs.COMPTEUR_DIRECT.depense = dict(budget.directs)
        plafond = min(a.plafond, budget.reste_total - reglages.RESERVE_PAR_QUESTION * 10)
        print(budget.en_clair())
        if plafond <= 0:
            print("Budget trop bas : rien n'est dépensé.")
            sys.exit(1)
        with MonetaryCostManager(plafond):
            asyncio.run(estimer())
