"""
Banc d'essai : rejoue le bot sur des questions déjà RÉSOLUES et mesure son score.

  python banc.py questions                 relève les questions résolues (gratuit)
  python banc.py estimer --variante actuel --questions 10 --repetitions 1 --plafond 1.5
                                           fait estimer chaque modèle (payant)
  python banc_analyse.py                   calcule les scores (gratuit, hors ligne)

Règles pour éviter de « tricher » sans le vouloir :
- Seulement des questions ouvertes après la date de fin des connaissances des
  modèles (Sonnet 5.5 et GPT-6.2 Sol : juin 2026 ; Gemini 4 : mars 2026). Ils ne
  peuvent donc pas connaître la réponse.
- Aucune recherche web : celle d'aujourd'hui donnerait la réponse. Le modèle voit
  la question telle que publiée, et « nous sommes le <date d'ouverture> ».
- Les modèles et les consignes sont exactement ceux du bot (oracle.py, reglages.py) :
  seule la variante choisie change un réglage.

Chaque estimation brute est gardée (question, modèle, répétition, variante).
Les façons de combiner (médiane, moyenne, bornes…) se comparent ensuite sans
nouvelle dépense.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import json
import logging
import math
import os
import random
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore", message=r".*does not support cost tracking.*")
logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(logging.ERROR)

from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    MetaculusClient,
    MonetaryCostManager,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.forecast_bots.official_bots import template_bot_2026_fall
from forecasting_tools.helpers.metaculus_client import ApiFilter

import budget as compteurs
import reglages
from budget import LlmPlafonne, lire_le_budget
from oracle import ClientLectureSeule, Oracle, _previsionniste

DOSSIER = Path(os.getenv("ORACLE_BANC", "banc-donnees"))
FICHIER_QUESTIONS = DOSSIER / "questions.json"
# Fin des connaissances la plus tardive des trois modèles : juin 2026. Marge large.
OUVERTES_APRES = datetime(2026, 9, 1, tzinfo=timezone.utc)
GRAINE = 2026

AUCUNE_RECHERCHE = (
    "No research report is available for this question. Rely only on the question "
    "text, its background information and your own knowledge as of today's date. "
    "Do not assume anything happened after today's date."
)

# Le réglage qui change d'une variante à l'autre, par modèle.
VARIANTES: dict[str, dict[str, dict]] = {
    # Exactement les réglages du bot aujourd'hui.
    "actuel": {},
    # Raisonnement élevé demandé explicitement à chaque modèle.
    "fort": {
        "openrouter/anthropic/": {
            "extra_body": {"reasoning": {"effort": "high"}},
            "max_tokens": 24_000,
        },
        "anthropic/": {"reasoning_effort": "high", "max_tokens": 24_000},
        "openai/": {"reasoning_effort": "high", "max_tokens": 24_000},
        "openrouter/google/": {
            "extra_body": {"reasoning": {"effort": "high"}},
            "max_tokens": 24_000,
        },
    },
}


# Variantes qui remplacent un prévisionniste (indice dans PREVISIONNISTES).
# Les autres modèles sont repris de la variante « actuel » à l'analyse.
REMPLACEMENTS: dict[str, dict[int, str]] = {
    "opus": {0: "openrouter/anthropic/claude-opus-5.5"},
}
VARIANTES["opus"] = {}


def modele_de(variante: str, indice: int) -> str:
    return REMPLACEMENTS.get(variante, {}).get(indice, reglages.PREVISIONNISTES[indice])


def reglage(variante: str, modele: str) -> dict:
    for prefixe, reglages_modele in VARIANTES[variante].items():
        if modele.startswith(prefixe):
            return dict(reglages_modele)
    return {}


######################### Date « de l'époque » #########################

_date_simulee: contextvars.ContextVar[datetime | None] = contextvars.ContextVar(
    "date_simulee", default=None
)


class _DateSimulee(datetime):
    """Remplace datetime dans les consignes du modèle officiel : « Today is … »."""

    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        simulee = _date_simulee.get()
        if simulee is None:
            return datetime.now(tz)
        return simulee if tz is None else simulee.astimezone(tz)


template_bot_2026_fall.datetime = _DateSimulee  # type: ignore[attr-defined]


######################### Relever les appels #########################

_appels: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "appels", default=None
)


class LlmBanc(LlmPlafonne):
    """Comme le bot, mais garde les jetons (dont ceux de réflexion) et le coût."""

    async def _call_litellm(self, prompt):
        reponse = await super()._call_litellm(prompt)
        appels = _appels.get()
        if appels is not None:
            usage = getattr(reponse, "usage", None)
            details = getattr(usage, "completion_tokens_details", None)
            appels.append(
                {
                    "modele": self.model,
                    "lus": getattr(usage, "prompt_tokens", 0) or 0,
                    "ecrits": getattr(usage, "completion_tokens", 0) or 0,
                    "reflexion": getattr(details, "reasoning_tokens", 0) or 0,
                    "cout": compteurs.cout_d_un_appel(self.model, reponse),
                }
            )
        return reponse


def creer_le_bot(variante: str) -> Oracle:
    llms = {}
    for i in range(1, len(reglages.PREVISIONNISTES) + 1):
        modele = modele_de(variante, i - 1)
        reglages_modele = {
            "timeout": 400,
            "allowed_tries": 2,
            "max_tokens": reglages.MAX_JETONS,
            **reglage(variante, modele),
        }
        llms[f"forecaster_{i}"] = LlmBanc(model=modele, **reglages_modele)
    llms["default"] = llms["forecaster_1"]
    for role, essais in (("summarizer", 2), ("parser", 3)):
        llms[role] = LlmBanc(model=reglages.ASSISTANT, timeout=120, allowed_tries=essais)
    llms["researcher"] = None
    return Oracle(publier=False, metaculus_client=ClientLectureSeule(), llms=llms)


######################### Questions #########################

TYPES = {
    "binary": BinaryQuestion,
    "multiple_choice": MultipleChoiceQuestion,
    "numeric": NumericQuestion,
    "discrete": NumericQuestion,
    "date": DateQuestion,
}


def type_de(question) -> str:
    if isinstance(question, DateQuestion):
        return "date"
    if isinstance(question, MultipleChoiceQuestion):
        return "multiple_choice"
    if isinstance(question, NumericQuestion):
        return "numeric"
    return "binary"


def resolution_utilisable(question) -> bool:
    try:
        r = question.typed_resolution
    except Exception:
        return False
    if r is None:
        return False
    nom = getattr(r, "value", r)
    return nom not in ("annulled", "ambiguous")


def relever_les_questions(tournois: list[int | str]) -> list[dict]:
    client = MetaculusClient()
    trouvees = []
    for tournoi in tournois:
        # « public » : toutes les questions publiques de Metaculus (hors tournoi
        # des bots, dont les réponses restent cachées jusqu'à la fin de saison).
        filtre = ApiFilter(
            allowed_tournaments=None if tournoi == "public" else [tournoi],
            allowed_statuses=["resolved"],
            allowed_types=["binary", "multiple_choice", "numeric", "discrete", "date"],
            group_question_mode="unpack_subquestions",
            open_time_gt=OUVERTES_APRES,
        )
        lot = asyncio.run(
            client.get_questions_matching_filter(
                filtre, num_questions=400, error_if_question_target_missed=False
            )
        )
        print(f"Tournoi {tournoi} : {len(lot)} questions résolues.")
        trouvees += lot
    # Diagnostic : la liste ne donne aucune réponse.
    if trouvees and all(q.resolution_string is None for q in trouvees):
        exemple = trouvees[0].api_json.get("question", {})
        print(f"Champs : {sorted(exemple)}")
        print(f"Statut : {exemple.get('status')} ; resolution : {exemple.get('resolution')!r} ; "
              f"resolution_set_time : {exemple.get('resolution_set_time')} ; "
              f"post status : {trouvees[0].api_json.get('status')} ; "
              f"resolved : {trouvees[0].api_json.get('resolved')}")
    uniques = {}
    ecartees: dict[str, int] = {}
    for q in trouvees:
        if not q.open_time or q.open_time <= OUVERTES_APRES:
            raison = "ouverte trop tôt"
        elif not resolution_utilisable(q):
            raison = f"résolution inutilisable ({str(q.resolution_string)[:20]})"
        else:
            uniques.setdefault(q.id_of_question, q)
            continue
        ecartees[raison] = ecartees.get(raison, 0) + 1
    print(f"Écartées : {ecartees}")
    questions = sorted(uniques.values(), key=lambda q: q.id_of_question)
    # Ordre tiré au hasard une fois pour toutes : « les 30 premières » est un
    # échantillon représentatif, le même pour toutes les variantes.
    random.Random(GRAINE).shuffle(questions)
    return [{"type": type_de(q), "question": q.to_json()} for q in questions]


POLYMARKET = "https://gamma-api.polymarket.com/markets"
# Marchés ouverts avant cette date seulement : ils ont eu le temps d'être
# tranchés, et l'échantillon n'est pas fait que de paris du jour même.
FIN_DES_OUVERTURES = datetime(2026, 12, 1, tzinfo=timezone.utc)


def choisir_la_forme(requests):
    """L'API de Polymarket refuse certains filtres : on garde la première forme
    de requête qui renvoie des marchés récents."""
    debut = OUVERTES_APRES.strftime("%Y-%m-%dT%H:%M:%SZ")
    fin_min, fin_max = "2026-10-01T00:00:00Z", "2026-12-12T00:00:00Z"
    formes = [
        (POLYMARKET + "/keyset", {"closed": "true", "limit": 100, "end_date_min": fin_min,
                                  "end_date_max": fin_max, "volume_num_min": 20000,
                                  "order": "id", "ascending": "false"}),
        (POLYMARKET + "/keyset", {"closed": "true", "limit": 100, "end_date_min": fin_min,
                                  "end_date_max": fin_max, "order": "id", "ascending": "false"}),
        (POLYMARKET + "/keyset", {"closed": "true", "limit": 100, "volume_num_min": 20000,
                                  "order": "id", "ascending": "false"}),
        (POLYMARKET + "/keyset", {"closed": "true", "limit": 100, "end_date_min": fin_min,
                                  "end_date_max": fin_max, "liquidity_num_min": 5000}),
        (POLYMARKET + "/keyset", {"closed": "true", "limit": 100, "end_date_min": fin_min,
                                  "end_date_max": fin_max}),
        (POLYMARKET + "/keyset", {"closed": "true", "limit": 100, "start_date_min": debut}),
        (POLYMARKET + "/keyset", {"closed": "true", "limit": 100, "end_date_min": debut}),
        (POLYMARKET + "/keyset", {"closed": "true", "limit": 100, "order": "id", "ascending": "false"}),
        (POLYMARKET + "/keyset", {"closed": "true", "limit": 100, "order": "startDate", "ascending": "false"}),
        (POLYMARKET, {"closed": "true", "limit": 100, "end_date_min": debut}),
        (POLYMARKET, {"closed": "true", "limit": 100, "order": "id", "ascending": "false"}),
    ]
    for adresse, params in formes:
        try:
            r = requests.get(adresse, params=params, timeout=60)
            d = r.json() if r.ok else None
        except Exception as erreur:
            print(f"Polymarket {params} : {type(erreur).__name__}")
            continue
        lot = (d.get("markets") or d.get("data") or []) if isinstance(d, dict) else (d or [])
        dates = sorted(str(m.get("startDate", ""))[:10] for m in lot)
        print(f"Polymarket {adresse[-6:]} {params} : {r.status_code}, {len(lot)} marchés, "
              f"débuts {dates[:1]}…{dates[-1:]}")
        recentes = sum(1 for d in dates if d >= debut[:10])
        print(f"   dont {recentes} ouverts après {debut[:10]}")
        if lot and recentes >= 10:
            return adresse, params
    raise RuntimeError("Aucune forme de requête Polymarket ne donne de marchés récents.")
import re

# Paris sportifs, météo, scores exacts : rien de tel au tournoi Metaculus.
EXCLUS_RE = re.compile(
    r" vs\.? |Up or Down|O/U|Spread|Over/Under|Handicap|Exact Score|halftime|"
    r"win on \d{4}-\d\d-\d\d|temperature|both teams|goals|points scored|"
    r"\bdraw\b|FIFA|UEFA|NBA|NFL|NHL|MLB|UFC|Premier League|Grand Prix|tennis|"
    r"\bvs\b|Map \d|Game \d|Set \d",
    re.IGNORECASE,
)
CRYPTO_RE = re.compile(r"Bitcoin|Ethereum|Solana|XRP|BTC|ETH|Dogecoin|crypto", re.IGNORECASE)
MAX_CRYPTO = 20


def relever_polymarket(maximum: int = 300) -> list[dict]:
    """
    Marchés Polymarket oui/non déjà tranchés, ouverts après la fin des
    connaissances des modèles. Metaculus cache les réponses aux comptes de bot :
    Polymarket donne ici de vraies questions courtes avec leur résultat.
    Un seul marché par événement, et sans les paris sportifs ou « hausse ou
    baisse », trop éloignés des questions du tournoi.
    """
    import requests

    gardes, evenements, curseur, pages, forme = [], set(), None, 0, None
    rejets: dict[str, int] = {}
    crypto = 0
    parametres = {
        "closed": "true",
        "start_date_min": OUVERTES_APRES.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "volume_num_min": 20000,
        "limit": 100,
    }
    while len(gardes) < maximum and pages < 2000:
        pages += 1
        if forme is None:
            forme = choisir_la_forme(requests)
        if forme[0] == POLYMARKET:
            suite = {"offset": (pages - 1) * 100}
        else:
            suite = {"after_cursor": curseur} if curseur else {}
        reponse = requests.get(forme[0], params={**forme[1], **suite}, timeout=60)
        reponse.raise_for_status()
        donnees = reponse.json()
        if isinstance(donnees, dict):
            lot = donnees.get("markets") or donnees.get("data") or []
            curseur = donnees.get("next_cursor") or donnees.get("nextCursor")
        else:
            lot, curseur = donnees, None
        if not lot:
            break
        for m in lot:
            try:
                issues = json.loads(m.get("outcomes") or "[]")
                prix = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
                ouverture = datetime.fromisoformat(m["startDate"].replace("Z", "+00:00"))
            except Exception:
                continue
            evenement = (m.get("events") or [{}])[0].get("id") or m.get("id")
            raison = (
                "pas oui/non" if issues != ["Yes", "No"]
                else "pas tranché" if sorted(prix) != [0.0, 1.0]
                else "trop tôt" if ouverture <= OUVERTES_APRES
                else "trop récent" if ouverture >= FIN_DES_OUVERTURES
                else "petit volume" if float(m.get("volumeNum") or m.get("volume") or 0) < 20000
                else "même événement" if evenement in evenements
                else "sport ou météo" if EXCLUS_RE.search(m.get("question", ""))
                else "trop de crypto" if CRYPTO_RE.search(m.get("question", "")) and crypto >= MAX_CRYPTO
                else None
            )
            if raison:
                rejets[raison] = rejets.get(raison, 0) + 1
                continue
            evenements.add(evenement)
            crypto += bool(CRYPTO_RE.search(m.get("question", "")))
            q = BinaryQuestion(
                question_text=m["question"],
                background_info="",
                resolution_criteria=m.get("description") or "",
                fine_print="",
                id_of_question=10**9 + int(m["id"]),
                id_of_post=10**9 + int(m["id"]),
                page_url=f"https://polymarket.com/market/{m.get('slug', '')}",
                open_time=ouverture,
                close_time=None,
                resolution_string="yes" if prix[0] == 1.0 else "no",
            )
            gardes.append({"type": "binary", "question": q.to_json()})
        if forme[0] != POLYMARKET and not curseur:
            break
        debuts = [str(m.get("startDate", "")) for m in lot]
        if pages % 200 == 1:
            print(f"Page {pages} : débuts de {min(debuts)[:10]} à {max(debuts)[:10]}")
        if debuts and max(debuts) < OUVERTES_APRES.strftime("%Y-%m-%d"):
            break  # on est remonté avant septembre : fini.
    print(f"Polymarket : {len(gardes)} marchés gardés, {pages} pages lues, rejets : {rejets}")
    random.Random(GRAINE).shuffle(gardes)
    return gardes


def charger_les_questions() -> list:
    lignes = json.loads(FICHIER_QUESTIONS.read_text(encoding="utf-8"))
    return [TYPES[l["type"]].from_json(l["question"]) for l in lignes]


######################### Estimer #########################


def en_donnees(question, prevision) -> object:
    valeur = prevision.prediction_value
    if isinstance(question, BinaryQuestion):
        return float(valeur)
    if isinstance(question, MultipleChoiceQuestion):
        return {o.option_name: o.probability for o in valeur.predicted_options}
    return [[p.value, p.percentile] for p in valeur.get_cdf()]


def chemin_resultats(variante: str) -> Path:
    return DOSSIER / "resultats" / f"{variante}.jsonl"


def deja_faites(variante: str) -> set[tuple]:
    chemin = chemin_resultats(variante)
    if not chemin.exists():
        return set()
    faites = set()
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        r = json.loads(ligne)
        if r.get("prevision") is not None:
            faites.add((r["question"], r["modele"], r["repetition"]))
    return faites


async def une_estimation(bot, question, indice, repetition, variante, verrou):
    modele = modele_de(variante, indice)
    appels: list = []
    _appels.set(appels)
    _previsionniste.set(f"forecaster_{indice + 1}")
    _date_simulee.set(question.open_time)
    ligne = {
        "question": question.id_of_question,
        "modele": modele,
        "repetition": repetition,
        "variante": variante,
    }
    try:
        prevision = await bot._make_prediction(question, AUCUNE_RECHERCHE)
        ligne["prevision"] = en_donnees(question, prevision)
    except Exception as erreur:
        ligne["prevision"] = None
        ligne["erreur"] = f"{type(erreur).__name__}: {str(erreur)[:200]}"
    ligne["appels"] = appels
    ligne["cout"] = round(sum(a["cout"] for a in appels), 5)
    async with verrou:
        chemin = chemin_resultats(variante)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        with chemin.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
    return ligne


async def estimer(variante, nombre, repetitions, modeles):
    bot = creer_le_bot(variante)
    questions = charger_les_questions()[:nombre]
    for q in questions:
        bot._note_pads.append(await bot._initialize_notepad(q))
    faites = deja_faites(variante)
    taches = [
        (q, i, r)
        for q in questions
        for r in range(repetitions)
        for i in modeles
        if (q.id_of_question, modele_de(variante, i), r) not in faites
    ]
    print(f"{len(taches)} estimations à faire ({len(questions)} questions).")
    verrou = asyncio.Lock()
    limite = asyncio.Semaphore(6)

    async def borne(*args):
        async with limite:
            return await une_estimation(bot, *args, variante, verrou)

    lignes = await asyncio.gather(*[borne(q, i, r) for q, i, r in taches])
    cout = sum(l["cout"] for l in lignes)
    echecs = sum(1 for l in lignes if l["prevision"] is None)
    print(f"Fait : {len(lignes)} estimations, {echecs} échecs, coût calculé {cout:.2f} $.")
    return lignes


######################### Score #########################
# Score « baseline » de Metaculus (logarithmique, 0 = pas mieux que le hasard,
# plus haut = mieux) et Brier pour le binaire.


def _p(x: float) -> float:
    return min(max(x, 1e-4), 1 - 1e-4)


def score_binaire(p: float, oui: bool) -> float:
    return 100 * (1 + math.log2(_p(p if oui else 1 - p)))


def score_choix(probas: dict[str, float], bonne: str) -> float:
    n = len(probas)
    return 100 * (1 + math.log(_p(probas.get(bonne, 0.0))) / math.log(n))


def score_continu(cdf: list[list[float]], valeur: float, question) -> float:
    """Masse de la case qui contient la réponse, comparée à une répartition
    uniforme (200 cases ; 5 % par borne ouverte, comme Metaculus)."""
    valeurs = [v for v, _ in cdf]
    probas = [p for _, p in cdf]
    n = len(cdf) - 1
    ouvertes = int(bool(question.open_lower_bound)) + int(bool(question.open_upper_bound))
    if valeur < valeurs[0]:
        masse = probas[0]
        uniforme = 0.05 if question.open_lower_bound else 1e-4
    elif valeur >= valeurs[-1]:
        masse = 1 - probas[-1]
        uniforme = 0.05 if question.open_upper_bound else 1e-4
    else:
        i = max(j for j in range(n) if valeurs[j] <= valeur)
        masse = probas[i + 1] - probas[i]
        uniforme = (1 - 0.05 * ouvertes) / n
    return 100 * math.log(max(masse, 1e-6) / uniforme) / 2


def valeur_resolue(question) -> object:
    r = question.typed_resolution
    if isinstance(question, BinaryQuestion):
        return bool(r)
    if isinstance(question, DateQuestion):
        if isinstance(r, datetime):
            return r.timestamp()
    if hasattr(r, "value") and isinstance(r.value, str):
        # Hors bornes sans valeur exacte
        return {"below_lower_bound": -math.inf, "above_upper_bound": math.inf}.get(r.value, r.value)
    return r


def scorer(question, prevision) -> float:
    vraie = valeur_resolue(question)
    if isinstance(question, BinaryQuestion):
        return score_binaire(prevision, vraie)
    if isinstance(question, MultipleChoiceQuestion):
        return score_choix(prevision, vraie)
    return score_continu(prevision, float(vraie), question)


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description="Banc d'essai de l'Oracle")
    analyseur.add_argument("etape", choices=["questions", "estimer"])
    analyseur.add_argument("--variante", choices=list(VARIANTES), default="actuel")
    analyseur.add_argument("--questions", type=int, default=10)
    analyseur.add_argument("--repetitions", type=int, default=1)
    analyseur.add_argument("--modeles", default="0,1,2", help="indices dans PREVISIONNISTES")
    analyseur.add_argument("--plafond", type=float, default=1.0, help="dollars max pour ce lancement")
    analyseur.add_argument("--tournois", default="")
    a = analyseur.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    DOSSIER.mkdir(parents=True, exist_ok=True)

    if a.etape == "questions":
        if a.tournois == "polymarket":
            lignes = relever_polymarket()
            FICHIER_QUESTIONS.write_text(json.dumps(lignes, ensure_ascii=False), encoding="utf-8")
            oui = sum(1 for l in lignes if l["question"].get("resolution_string") == "yes")
            print(f"{len(lignes)} questions gardées, dont {oui} résolues Oui.")
            sys.exit(0)
        tournois = [int(t) if t.strip().isdigit() else t.strip() for t in a.tournois.split(",") if t.strip()] or [
            MetaculusClient.CURRENT_AI_COMPETITION_ID,
            MetaculusClient.CURRENT_MINIBENCH_ID,
        ]
        lignes = relever_les_questions(tournois)
        FICHIER_QUESTIONS.write_text(json.dumps(lignes, ensure_ascii=False), encoding="utf-8")
        compte = {}
        for l in lignes:
            compte[l["type"]] = compte.get(l["type"], 0) + 1
        print(f"{len(lignes)} questions gardées : {compte}")
        sys.exit(0)

    # Même garde-fou que le bot : plafonds de chaque fournisseur, plus le plafond
    # de ce lancement. Le moindre des deux s'applique.
    budget = lire_le_budget()
    if budget.questions_possibles < 1:
        print("Plafond du bot presque atteint : le banc ne dépense rien.")
        sys.exit(1)
    compteurs.COMPTEUR_DIRECT.depense = dict(budget.directs)
    plafond = min(a.plafond, budget.reste_total - reglages.RESERVE_PAR_QUESTION * 10)
    print(budget.en_clair())
    print(f"Plafond de ce lancement : {plafond:.2f} $.")
    if plafond <= 0:
        sys.exit(1)
    modeles = [int(i) for i in a.modeles.split(",")]
    with MonetaryCostManager(plafond):
        asyncio.run(estimer(a.variante, a.questions, a.repetitions, modeles))
