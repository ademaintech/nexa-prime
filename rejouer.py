"""
Simulation du score : rejoue plusieurs façons de combiner les estimations
gardées dans le journal, sur les questions déjà tranchées. Gratuit, hors ligne.

  python rejouer.py [chemin/du/journal.csv]

Chaque ligne du journal garde les six estimations complètes (colonne
« estimations ») et de quoi rebâtir la question (« question »). On recalcule la
prévision de chaque variante, puis son score logarithmique, et on compare à la
version en production sur les MÊMES questions : écart moyen, intervalle de
confiance (rééchantillonnage apparié) et pire dixième.

Ce n'est pas le score officiel (le peer score dépend des autres bots), mais un
écart entre deux variantes du même bot s'y traduit presque à l'identique.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from datetime import datetime
from pathlib import Path

import journal

NOMS = {"claude": "Claude", "gpt": "GPT", "gemini": "Gemini"}


def famille(modele: str) -> str:
    bas = modele.lower()
    return next((nom for mot, nom in NOMS.items() if mot in bas), modele)


########################## Combinaisons ##########################


def _logit(p: float) -> float:
    p = min(max(p, 1e-3), 1 - 1e-3)
    return math.log(p / (1 - p))


def _sig(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _borne(p: float, bas=0.02, haut=0.98) -> float:
    return min(max(p, bas), haut)


def variantes_binaires(estimations: list[dict]) -> dict[str, float]:
    ps = [float(e["valeur"]) for e in estimations]
    par_famille: dict[str, list[float]] = {}
    for e in estimations:
        par_famille.setdefault(famille(e["modele"]), []).append(_logit(float(e["valeur"])))
    familles = [statistics.fmean(v) for v in par_famille.values()]
    return {
        "production : moyenne des cotes, 2-98 %": _borne(_sig(statistics.fmean(map(_logit, ps)))),
        "médiane, 2-98 %": _borne(statistics.median(ps)),
        "moyenne simple, 2-98 %": _borne(statistics.fmean(ps)),
        "familles à poids égal, 2-98 %": _borne(_sig(statistics.fmean(familles))),
        "moyenne des cotes, 1-99 %": _borne(_sig(statistics.fmean(map(_logit, ps))), 0.01, 0.99),
    }


def variantes_choix(estimations: list[dict]) -> dict[str, dict[str, float]]:
    options = list(estimations[0]["valeur"])

    def normer(d):
        total = sum(d.values()) or 1
        return {k: v / total for k, v in d.items()}

    return {
        "production : moyenne": normer(
            {o: statistics.fmean(e["valeur"].get(o, 0) for e in estimations) for o in options}
        ),
        "médiane": normer(
            {o: statistics.median(e["valeur"].get(o, 0) for e in estimations) for o in options}
        ),
    }


def variantes_courbes(estimations: list[dict], question) -> dict[str, list[tuple[float, float]]]:
    """Courbes (valeur, probabilité cumulée) de chaque variante."""
    from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile

    courbes, familles = [], []
    for e in estimations:
        points = [Percentile(percentile=p, value=v) for p, v in e["valeur"]]
        cdf = NumericDistribution.from_question(points, question).get_cdf()
        courbes.append(cdf)
        familles.append(famille(e["modele"]))
    axe = [pt.value for pt in courbes[0]]
    colonnes = list(zip(*[[pt.percentile for pt in c] for c in courbes]))
    par_famille: dict[str, list[int]] = {}
    for i, f in enumerate(familles):
        par_famille.setdefault(f, []).append(i)

    def familles_egales(col):
        return statistics.fmean(statistics.fmean(col[i] for i in idx) for idx in par_famille.values())

    return {
        "production : moyenne des courbes": list(zip(axe, map(statistics.fmean, colonnes))),
        "médiane des courbes": list(zip(axe, map(statistics.median, colonnes))),
        "familles à poids égal": list(zip(axe, map(familles_egales, colonnes))),
    }


############################# Scores #############################


def score_binaire(p: float, oui: bool) -> float:
    """100 × ln(2p) : 0 pour 50 %, comme la référence de Metaculus."""
    return 100 * math.log(2 * (p if oui else 1 - p))


def score_choix(probas: dict[str, float], bonne: str) -> float:
    return 100 * math.log(max(probas.get(bonne, 0), 1e-4) * len(probas))


def score_courbe(courbe: list[tuple[float, float]], valeur: float, question) -> float:
    valeurs = [v for v, _ in courbe]
    probas = [p for _, p in courbe]
    n = len(courbe) - 1
    ouvertes = int(bool(question.open_lower_bound)) + int(bool(question.open_upper_bound))
    if valeur < valeurs[0]:
        masse, uniforme = probas[0], (0.05 if question.open_lower_bound else 1e-4)
    elif valeur >= valeurs[-1]:
        masse, uniforme = 1 - probas[-1], (0.05 if question.open_upper_bound else 1e-4)
    else:
        i = max(j for j in range(n) if valeurs[j] <= valeur)
        masse, uniforme = probas[i + 1] - probas[i], (1 - 0.05 * ouvertes) / n
    return 100 * math.log(max(masse, 1e-6) / uniforme) / 2


def valeur_numerique(resultat: str, question) -> float | None:
    if resultat == "above_upper_bound":
        return math.inf
    if resultat == "below_lower_bound":
        return -math.inf
    try:
        return float(resultat)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(resultat.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def scores_d_une_ligne(r: dict) -> dict[str, float]:
    from forecasting_tools import (
        BinaryQuestion,
        DateQuestion,
        MultipleChoiceQuestion,
        NumericQuestion,
    )

    resultat = (r.get("resultat") or "").strip()
    try:
        estimations = [e for e in json.loads(r.get("estimations") or "[]") if e.get("valeur") is not None]
    except json.JSONDecodeError:
        return {}
    if not resultat or not estimations or resultat in ("annulled", "ambiguous"):
        return {}
    genre = r.get("type", "")
    if genre == "Binary":
        oui = resultat.lower() == "yes"
        return {k: score_binaire(p, oui) for k, p in variantes_binaires(estimations).items()}
    if genre == "MultipleChoice":
        return {k: score_choix(p, resultat) for k, p in variantes_choix(estimations).items()}
    if genre in ("Numeric", "Date", "Discrete"):
        classe = DateQuestion if genre == "Date" else NumericQuestion
        try:
            question = classe.from_json(json.loads(r.get("question") or "{}"))
        except Exception:  # noqa: BLE001
            return {}
        valeur = valeur_numerique(resultat, question)
        if valeur is None:
            return {}
        return {
            k: score_courbe(c, valeur, question)
            for k, c in variantes_courbes(estimations, question).items()
        }
    _ = (BinaryQuestion, MultipleChoiceQuestion)
    return {}


def comparer(lignes: list[dict], graine: int = 42) -> str:
    par_genre: dict[str, list[dict[str, float]]] = {}
    for r in lignes:
        scores = scores_d_une_ligne(r)
        if scores:
            par_genre.setdefault(r.get("type", "?"), []).append(scores)
    if not par_genre:
        return "Aucune question tranchée avec ses estimations complètes pour l'instant."
    hasard = random.Random(graine)
    sortie = []
    for genre, liste in par_genre.items():
        reference = next(iter(liste[0]))
        sortie.append(f"\n{genre} : {len(liste)} questions tranchées. Référence : {reference}.")
        for variante in liste[0]:
            moyenne = statistics.fmean(s[variante] for s in liste)
            pire = sorted(s[variante] for s in liste)[: max(1, len(liste) // 10)]
            ligne = f"  {variante} : {moyenne:+.1f} par question, pire dixième {statistics.fmean(pire):+.1f}"
            if variante != reference and len(liste) >= 3:
                ecarts = [s[variante] - s[reference] for s in liste]
                tirages = sorted(
                    statistics.fmean(hasard.choices(ecarts, k=len(ecarts))) for _ in range(5000)
                )
                bas, haut = tirages[125], tirages[4875]
                net = "  (NET)" if bas > 0 or haut < 0 else ""
                ligne += f" ; écart {statistics.fmean(ecarts):+.1f} [{bas:+.1f} ; {haut:+.1f}]{net}"
            sortie.append(ligne)
    return "\n".join(sortie)


if __name__ == "__main__":
    chemin = Path(sys.argv[1]) if len(sys.argv) > 1 else journal.chemin_public()
    print(comparer(journal.lire(chemin)))
