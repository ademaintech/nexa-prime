"""
Lance l'Oracle.

  python main.py                    essai : zone d'entraînement, rien n'est publié
  python main.py --mode repetition  publie dans la zone d'entraînement (sans score)
  python main.py --mode tournoi     publie dans les tournois, seulement si la
                                    variable ORACLE_ACTIF vaut « oui »
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore", message=r".*does not support cost tracking.*")
logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(logging.ERROR)

import litellm
from litellm.integrations.custom_logger import CustomLogger
from forecasting_tools import (
    ForecastReport,
    MetaculusClient,
    MetaculusQuestion,
    MonetaryCostManager,
)

import reglages
from budget import Budget, CompteurIllisible, lire_le_budget
from oracle import Oracle

MODES = ("essai", "repetition", "tournoi")
DOSSIER_RAPPORTS = Path("rapports")


class CompteParModele(CustomLogger):
    """Additionne, pour chaque modèle, le nombre d'appels, de jetons et le coût."""

    def __init__(self) -> None:
        super().__init__()
        self.lignes: dict[str, list[float]] = {}

    def _noter(self, kwargs, reponse) -> None:
        modele = str(kwargs.get("model", "?"))
        usage = getattr(reponse, "usage", None)
        ligne = self.lignes.setdefault(modele, [0, 0, 0, 0.0])
        ligne[0] += 1
        ligne[1] += getattr(usage, "prompt_tokens", 0) or 0
        ligne[2] += getattr(usage, "completion_tokens", 0) or 0
        ligne[3] += kwargs.get("response_cost") or 0.0

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._noter(kwargs, response_obj)

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._noter(kwargs, response_obj)

    def en_clair(self) -> list[str]:
        if not self.lignes:
            return []
        lignes = ["", "Coût par modèle (appels, jetons lus, jetons écrits, coût) :"]
        for modele, (n, entree, sortie, cout) in sorted(
            self.lignes.items(), key=lambda kv: -kv[1][3]
        ):
            lignes.append(
                f"- {modele} : {n:.0f} appels, {entree:.0f} lus, "
                f"{sortie:.0f} écrits, {cout:.3f} $"
            )
        return lignes


COMPTE = CompteParModele()


def est_actif() -> bool:
    return os.getenv("ORACLE_ACTIF", "").strip().lower() == "oui"


def cles_manquantes() -> list[str]:
    return [
        nom
        for nom in ("METACULUS_TOKEN", "OPENROUTER_API_KEY")
        if not os.getenv(nom, "").strip()
    ]


def tournois_vises(mode: str) -> list[int | str]:
    if mode != "tournoi":
        return [reglages.ZONE_ENTRAINEMENT]
    choix = [t.strip() for t in os.getenv("ORACLE_TOURNOIS", "").split(",")]
    choix = [int(t) if t.isdigit() else t for t in choix if t]
    return choix or [
        MetaculusClient.CURRENT_AI_COMPETITION_ID,
        MetaculusClient.CURRENT_MINIBENCH_ID,
    ]


def trier_les_questions(
    questions: list[MetaculusQuestion], *, sauter_deja_faites: bool, maximum: int
) -> list[MetaculusQuestion]:
    uniques: dict[object, MetaculusQuestion] = {}
    for question in questions:
        if sauter_deja_faites and question.already_forecasted:
            continue
        uniques.setdefault(question.id_of_question or question.page_url, question)
    loin = datetime.max.replace(tzinfo=timezone.utc)
    triees = sorted(uniques.values(), key=lambda q: q.close_time or loin)
    return triees[:maximum]


def charger_les_questions(
    client: MetaculusClient, tournois: list[int | str]
) -> tuple[list[MetaculusQuestion], list[str]]:
    questions, problemes = [], []
    for tournoi in tournois:
        try:
            questions += client.get_all_open_questions_from_tournament(tournoi)
        except Exception as erreur:
            problemes.append(
                f"Tournoi {tournoi} illisible ({type(erreur).__name__})"
            )
    return questions, problemes


def resumer(texte: str) -> None:
    """Affiche le texte sur la page du réveil, dans GitHub."""
    resume_github = os.getenv("GITHUB_STEP_SUMMARY")
    if resume_github:
        with open(resume_github, "a", encoding="utf-8") as fichier:
            fichier.write(texte + "\n")


def signaler_le_plafond(budget: Budget) -> None:
    texte = (
        f"🛑 Plafond de dépenses atteint. {budget.en_clair()} "
        "Aucune question n'est traitée, rien n'est dépensé."
    )
    print(texte)
    resumer(texte)
    # Lu par tournoi.yaml, qui coupe alors les réveils.
    sortie_github = os.getenv("GITHUB_OUTPUT")
    if sortie_github:
        with open(sortie_github, "a", encoding="utf-8") as fichier:
            fichier.write("plafond=atteint\n")


def ecrire_le_bilan(
    mode: str,
    questions: list[MetaculusQuestion],
    resultats: list,
    problemes: list[str],
    budget: Budget,
) -> str:
    publie = mode != "essai"
    lignes = [f"# L'Oracle, mode {mode}", ""]
    lignes.append(
        "Les prévisions ont été publiées sur Metaculus."
        if publie
        else "Rien n'a été publié."
    )
    lignes += [f"- ⚠️ {probleme}" for probleme in problemes]
    if not questions:
        lignes += ["", "Aucune nouvelle question."]
    cout = 0.0
    for question, resultat in zip(questions, resultats):
        lien = f"[{question.question_text}]({question.page_url})"
        if not isinstance(resultat, ForecastReport):
            lignes += ["", f"- ❌ {lien} : échec ({type(resultat).__name__})"]
            continue
        cout += resultat.price_estimate or 0
        lignes += ["", f"- ✅ {lien}"]
        if mode != "tournoi":
            # En tournoi, les journaux d'un dépôt public sont lisibles par tous :
            # on n'y montre pas la prévision.
            lisible = resultat.make_readable_prediction(resultat.prediction)
            lignes += ["", *[f"      {ligne}" for ligne in lisible.splitlines()]]
        if resultat.errors:
            lignes.append(f"  ({len(resultat.errors)} estimation(s) écartée(s))")
    if questions:
        lignes += ["", f"Coût estimé de ce réveil : {cout:.2f} $"]
        lignes += COMPTE.en_clair()
    lignes += ["", budget.en_clair()]
    if budget.reste_cle is None:
        lignes.append(
            "⚠️ Ta clé OpenRouter n'a pas de limite de crédit. Ajoute-la : c'est la "
            "protection la plus sûre (voir le README)."
        )
    texte = "\n".join(lignes) + "\n"
    resumer(texte)
    return texte


def enregistrer_les_rapports(resultats: list) -> None:
    DOSSIER_RAPPORTS.mkdir(exist_ok=True)
    for numero, rapport in enumerate(resultats, start=1):
        if isinstance(rapport, ForecastReport):
            chemin = DOSSIER_RAPPORTS / f"question-{numero}.md"
            chemin.write_text(rapport.explanation, encoding="utf-8")


def lancer(mode: str, max_questions: int | None = None) -> int:
    """Renvoie 0 si tout va bien, 1 s'il faut que quelqu'un regarde."""
    if mode == "tournoi" and not est_actif():
        print("L'Oracle est en pause (ORACLE_ACTIF ne vaut pas « oui »). Rien à faire.")
        return 0
    manquantes = cles_manquantes()
    if manquantes:
        print(f"Il manque : {', '.join(manquantes)}. Voir le mode d'emploi (README).")
        return 1

    en_tournoi = mode == "tournoi"
    try:
        budget = lire_le_budget()
    except CompteurIllisible as erreur:
        texte = (
            f"Compteur de dépenses illisible ({erreur}). Par prudence, le bot ne fait "
            "rien et réessaiera au prochain réveil."
        )
        print(texte)
        resumer(texte)
        return 1
    if budget.questions_possibles < 1:
        signaler_le_plafond(budget)
        # En tournoi, c'est tournoi.yaml qui prévient, une seule fois.
        return 0 if en_tournoi else 1

    if COMPTE not in litellm.callbacks:
        litellm.callbacks.append(COMPTE)
    bot = Oracle(publier=mode != "essai")
    trouvees, problemes = charger_les_questions(
        bot.metaculus_client, tournois_vises(mode)
    )
    questions = trier_les_questions(
        trouvees,
        sauter_deja_faites=en_tournoi,
        maximum=min(
            budget.questions_possibles,
            (
                reglages.MAX_QUESTIONS_TOURNOI
                if en_tournoi
                else (max_questions or reglages.MAX_QUESTIONS_ESSAI)
            ),
        ),
    )
    with MonetaryCostManager(budget.reste):
        resultats = asyncio.run(
            bot.forecast_questions(questions, return_exceptions=True)
        )
    if not en_tournoi:
        enregistrer_les_rapports(resultats)
    print(ecrire_le_bilan(mode, questions, resultats, problemes, budget))

    tout_va_bien = all(isinstance(r, ForecastReport) for r in resultats)
    return 0 if tout_va_bien and not problemes else 1


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description="Lance l'Oracle")
    analyseur.add_argument("--mode", choices=MODES, default="essai")
    analyseur.add_argument(
        "--questions", type=int, default=None,
        help="essai et répétition : nombre maximal de questions",
    )
    arguments = analyseur.parse_args()
    mode_choisi = arguments.mode
    logging.basicConfig(
        level=logging.WARNING if mode_choisi == "tournoi" else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    sys.exit(lancer(mode_choisi, arguments.questions))
