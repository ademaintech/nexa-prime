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

from forecasting_tools import (
    ForecastReport,
    MetaculusClient,
    MetaculusQuestion,
    MonetaryCostManager,
)

import journal
import reglages
import budget as compteurs
from budget import Budget, CompteurIllisible, lire_le_budget
from oracle import Oracle

MODES = ("essai", "repetition", "tournoi")
DOSSIER_RAPPORTS = Path("rapports")




def est_actif() -> bool:
    return os.getenv("ORACLE_ACTIF", "").strip().lower() == "oui"


def cles_manquantes() -> list[str]:
    noms = ["METACULUS_TOKEN"] + [
        reglages.CLES[f] for f in sorted(compteurs.fournisseurs_utilises())
    ]
    return [nom for nom in noms if not os.getenv(nom, "").strip()]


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
    for question, resultat in zip(questions, resultats):
        lien = f"[{question.question_text}]({question.page_url})"
        if not isinstance(resultat, ForecastReport):
            lignes += ["", f"- ❌ {lien} : échec ({type(resultat).__name__})"]
            continue
        lignes += ["", f"- ✅ {lien}"]
        if mode != "tournoi":
            # En tournoi, les journaux d'un dépôt public sont lisibles par tous :
            # on n'y montre pas la prévision.
            lisible = resultat.make_readable_prediction(resultat.prediction)
            lignes += ["", *[f"      {ligne}" for ligne in lisible.splitlines()]]
        if resultat.errors:
            lignes.append(f"  ({len(resultat.errors)} estimation(s) écartée(s))")
    if questions:
        lignes += compteurs.PAR_MODELE.en_clair()
    if mode == "tournoi":
        try:
            import rejouer

            simulation = rejouer.comparer(journal.lire(journal.chemin_public()))
            if not simulation.startswith("Aucune"):
                lignes += ["", "Simulation du score (questions tranchées) :", simulation]
        except Exception as erreur:  # noqa: BLE001
            lignes.append(f"(Simulation du score indisponible : {type(erreur).__name__})")
    lignes += ["", budget.en_clair()]
    for nom, avant in budget.directs.items():
        pendant = compteurs.COMPTEUR_DIRECT.depense.get(nom, avant) - avant
        lignes.append(f"Dépensé pendant ce réveil chez {nom} : {pendant:.2f} $.")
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


def reposter_les_commentaires(client) -> list[str]:
    """Commentaires refusés à un réveil précédent : on les repose (règlement :
    chaque prévision du tournoi doit avoir son commentaire)."""
    problemes = []
    try:
        a_faire = journal.commentaires_a_reposter()
    except Exception as erreur:
        return [f"Commentaires en attente illisibles ({type(erreur).__name__})"]
    for r in a_faire:
        try:
            client.post_question_comment(int(r["post"]), r["a_reposter"])
            journal.commentaire_repose(r["post"])
        except Exception as erreur:
            problemes.append(
                f"Commentaire toujours refusé pour {r.get('lien')} ({type(erreur).__name__})"
            )
    return problemes


def tenir_le_journal(mode, questions, resultats, client) -> None:
    """Le journal ne doit jamais faire échouer un réveil."""
    try:
        journal.ranger(
            mode, [journal.ligne(mode, q, r) for q, r in zip(questions, resultats)]
        )
        journal.completer_les_resultats(client)
    except Exception as erreur:
        print(f"⚠️ Journal non mis à jour ({type(erreur).__name__}).")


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
    if budget.mode == "arret":
        signaler_le_plafond(budget)
        # En tournoi, c'est tournoi.yaml qui prévient, une seule fois.
        return 0 if en_tournoi else 1
    possibles = budget.questions_possibles
    for alerte in budget.alertes():
        print(alerte)
        resumer(alerte)
    if budget.mode == "economique":
        reglages.ORDRE_DES_ESTIMATIONS = [budget.previsionniste_eco()] * reglages.ESTIMATIONS_ECO
        possibles = budget.questions_possibles_eco

    bot = Oracle(publier=mode != "essai")
    trouvees, problemes = charger_les_questions(
        bot.metaculus_client, tournois_vises(mode)
    )
    if en_tournoi:
        problemes += reposter_les_commentaires(bot.metaculus_client)
    questions = trier_les_questions(
        trouvees,
        sauter_deja_faites=en_tournoi,
        maximum=min(
            possibles,
            (
                reglages.MAX_QUESTIONS_TOURNOI
                if en_tournoi
                else (max_questions or reglages.MAX_QUESTIONS_ESSAI)
            ),
        ),
    )
    compteurs.COMPTEUR_DIRECT.depense = dict(budget.directs)
    compteurs.PAR_MODELE.lignes = {}
    journal.CARNET.fiches = {}
    with MonetaryCostManager(budget.reste_total):
        resultats = asyncio.run(
            bot.forecast_questions(questions, return_exceptions=True)
        )
    if not en_tournoi:
        enregistrer_les_rapports(resultats)
    tenir_le_journal(mode, questions, resultats, bot.metaculus_client)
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
