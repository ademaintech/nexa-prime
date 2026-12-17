"""
Calcule les scores du banc d'essai, sans aucun appel payant.

  python banc_analyse.py [dossier]

Pour chaque façon de faire (variante de réglage, modèles gardés, nombre de
répétitions, combinaison, bornes), score moyen sur les mêmes questions que la
référence (le bot actuel), et l'écart avec un intervalle à 90 % (bootstrap
apparié). Un écart n'est « net » que si l'intervalle ne contient pas 0.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import banc
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion

REFERENCE = "actuel | 3 modèles | 1 rép. | médiane | bornes 1-99"


def charger(dossier: Path):
    banc.DOSSIER = dossier
    banc.FICHIER_QUESTIONS = dossier / "questions.json"
    questions = {q.id_of_question: q for q in banc.charger_les_questions()}
    estimations = defaultdict(list)  # (variante, question) -> lignes
    for fichier in sorted((dossier / "resultats").glob("*.jsonl")):
        for texte in fichier.read_text(encoding="utf-8").splitlines():
            ligne = json.loads(texte)
            if ligne.get("prevision") is not None:
                estimations[(ligne["variante"], ligne["question"])].append(ligne)
    # Une variante qui n'a fait estimer qu'une partie des modèles reprend les
    # autres de « actuel » (sauf le modèle qu'elle remplace).
    for (v, qid), lignes in list(estimations.items()):
        if v == "actuel":
            continue
        remplaces = {banc.reglages.PREVISIONNISTES[i] for i in banc.REMPLACEMENTS.get(v, {})}
        presents = {l["modele"] for l in lignes}
        for l in estimations.get(("actuel", qid), []):
            if l["modele"] not in remplaces and l["modele"] not in presents:
                lignes.append({**l, "variante": v})
    return questions, estimations


def logit(p):
    return math.log(p / (1 - p))


def combiner(question, previsions, facon, borne, extremiser=1.0):
    if isinstance(question, BinaryQuestion):
        p = statistics.median(previsions) if facon == "médiane" else statistics.fmean(previsions)
        if extremiser != 1.0:
            p = 1 / (1 + math.exp(-extremiser * logit(min(max(p, 1e-4), 1 - 1e-4))))
        return min(max(p, borne), 1 - borne)
    if isinstance(question, MultipleChoiceQuestion):
        options = previsions[0].keys()
        f = statistics.median if facon == "médiane" else statistics.fmean
        brut = {o: max(f([p.get(o, 0.0) for p in previsions]), borne) for o in options}
        total = sum(brut.values())
        return {o: v / total for o, v in brut.items()}
    # Continu : médiane ou moyenne point par point des fonctions de répartition.
    f = statistics.median if facon == "médiane" else statistics.fmean
    n = len(previsions[0])
    return [
        [previsions[0][i][0], f([p[i][1] for p in previsions])] for i in range(n)
    ]


def facons(variantes, modeles, max_rep):
    for v in variantes:
        for garder in [tuple(modeles)] + [(m,) for m in modeles]:
            for rep in range(1, max_rep + 1):
                for facon in ("médiane", "moyenne"):
                    if len(garder) * rep < 3 and facon == "moyenne":
                        continue
                    for borne in (0.01, 0.03, 0.05):
                        for ext in (1.0, 1.3):
                            if ext != 1.0 and borne != 0.01:
                                continue
                            yield v, garder, rep, facon, borne, ext


def nom(v, garder, rep, facon, borne, ext, tous):
    qui = f"{len(garder)} modèles" if len(garder) == len(tous) else garder[0].split("/")[-1]
    texte = f"{v} | {qui} | {rep} rép. | {facon} | bornes {round(borne*100)}-{round(100-borne*100)}"
    return texte + (f" | extrémisé x{ext}" if ext != 1.0 else "")


def evaluer(questions, estimations):
    variantes = sorted({v for v, _ in estimations})
    tous_modeles = sorted({l["modele"] for ls in estimations.values() for l in ls})
    max_rep = 1 + max(l["repetition"] for ls in estimations.values() for l in ls)
    scores = {}  # nom -> {question: score}
    briers = {}
    combos = []
    for v in variantes:
        modeles = sorted({l["modele"] for (vv, _), ls in estimations.items() if vv == v for l in ls})
        combos += [(c, modeles) for c in facons([v], modeles, max_rep)]
    for (v, garder, rep, facon, borne, ext), modeles in combos:
        n = nom(v, garder, rep, facon, borne, ext, modeles)
        par_q, par_b = {}, {}
        for qid, q in questions.items():
            lignes = [
                l for l in estimations.get((v, qid), [])
                if l["modele"] in garder and l["repetition"] < rep
            ]
            # Toutes les estimations prévues doivent être là : sinon la question
            # est laissée de côté pour cette façon de faire.
            if len(lignes) < len(garder) * rep:
                continue
            p = combiner(q, [l["prevision"] for l in lignes], facon, borne, ext)
            par_q[qid] = banc.scorer(q, p)
            if isinstance(q, BinaryQuestion):
                oui = bool(q.typed_resolution)
                par_b[qid] = (p - (1.0 if oui else 0.0)) ** 2
        if par_q:
            scores[n] = par_q
            briers[n] = par_b
    return scores, briers


def ecart(a, b, tirages=4000):
    communes = sorted(set(a) & set(b))
    if len(communes) < 3:
        return None
    d = [a[q] - b[q] for q in communes]
    hasard = random.Random(0)
    moyennes = sorted(
        statistics.fmean(hasard.choices(d, k=len(d))) for _ in range(tirages)
    )
    return statistics.fmean(d), moyennes[int(0.05 * tirages)], moyennes[int(0.95 * tirages)], len(communes)


def main(dossier: Path) -> str:
    questions, estimations = charger(dossier)
    scores, briers = evaluer(questions, estimations)
    lignes = [f"Questions au banc : {len(questions)}", ""]
    ref = scores.get(REFERENCE)
    if ref is None:
        return "La référence (bot actuel) n'a pas encore de résultats."
    lignes.append(
        f"Référence : {REFERENCE} : score moyen {statistics.fmean(ref.values()):.1f} "
        f"sur {len(ref)} questions (Brier binaire "
        f"{statistics.fmean(briers[REFERENCE].values()):.3f})."
    )
    lignes += ["", "Écart avec la référence (plus haut = mieux), intervalle à 90 % :"]
    resultats = []
    for n, s in scores.items():
        if n == REFERENCE:
            continue
        e = ecart(s, ref)
        if e:
            resultats.append((e[0], n, e))
    for moy, n, (m, bas, haut, k) in sorted(resultats, reverse=True):
        net = "NET" if bas > 0 or haut < 0 else "   "
        lignes.append(f"{net} {m:+6.1f} [{bas:+.1f} ; {haut:+.1f}] n={k:3d}  {n}")
    return "\n".join(lignes)


if __name__ == "__main__":
    print(main(Path(sys.argv[1] if len(sys.argv) > 1 else "banc-donnees")))
