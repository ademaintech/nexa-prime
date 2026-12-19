"""Recette indépendante de Nexa Prime, revue du 19 décembre 2026.

Exécution depuis la racine du dépôt, après installation des dépendances de test
    uv run --frozen python -m pytest -q -W ignore test_recette_nexa.py

Placer ce fichier à la racine d'une copie de travail. Utilise les fixtures du
projet et des modèles simulés. Aucune clé à fournir, aucune prévision publiée.
Les assertions décrivent le comportement attendu après correction. Les cas qui
échouent sur c837d6e sont documentés dans le rapport de contre-audit.
"""
import csv
import json
import math
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import pytest
import requests
from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile
from forecasting_tools.data_models.questions import DiscreteQuestion

import donnees
import journal
import main
import oracle
import rejouer
from tests.test_donnees import serie
from tests.test_oracle import monde, question_binaire, question_nombre, servir  # noqa: F401


def _tournoi(monkeypatch, questions):
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    monkeypatch.setenv("ORACLE_TOURNOIS", "1")
    servir(monkeypatch, {1: questions})


def _estimations():
    probabilites = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]
    return [
        {"modele": modele, "appel": i + 1,
         "valeur": [[p, x + i] for p, x in zip(probabilites, [10, 20, 30, 40, 50, 60])]}
        for i, modele in enumerate(["claude", "gpt", "gemini", "claude", "gpt", "gpt"])
    ]


def test_temoin_calendrier():
    from datetime import date
    assert donnees.seances_entre(date(2026, 12, 18), date(2027, 1, 1)) == 8


def test_temoin_fred_avec_donnee_absente():
    csv_source = "DATE,X\n2026-01-01,100\n2026-01-02,102\n2026-01-03,.\n2026-01-04,101\n"
    assert "1.5" in donnees.resume_fred("X", csv_source)


def test_discret_est_note():
    question = DiscreteQuestion(
        question_text="Nombre de réponses", lower_bound=-0.5, upper_bound=100.5,
        nominal_lower_bound=0, nominal_upper_bound=100,
        open_lower_bound=False, open_upper_bound=True,
        cdf_size=102, id_of_post=300, id_of_question=10300,
        page_url="https://www.metaculus.com/questions/300",
    )
    ligne = dict(mode="tournoi", type="Discrete", resultat="35", depot="ok",
                 question=journal.question_en_donnees(question),
                 estimations=json.dumps(_estimations()))
    scores = rejouer.scores_d_une_ligne(ligne)
    assert scores and all(math.isfinite(x) for x in scores.values()), "Résolution discrète écartée"


def test_rejeu_reproduit_la_courbe_finale():
    q = question_nombre()
    sorties = _estimations()
    predictions = [
        NumericDistribution.from_question(
            [Percentile(percentile=p, value=x) for p, x in estimation["valeur"]], q
        ) for estimation in sorties
    ]
    finale = oracle.moyenne_des_courbes(predictions, q).get_cdf()
    rejouee = rejouer.variantes_courbes(sorties, q)["production : moyenne des courbes"]
    assert len(rejouee) == len(finale)
    assert [v for v, _ in rejouee] == pytest.approx([p.value for p in finale])
    ecart = max(abs(p - pt.percentile) for (_, p), pt in zip(rejouee, finale))
    assert ecart <= 0.0000051, f"Écart de probabilité cumulée de {ecart:.8f}"


def test_seuil_interieur_attribue_au_bon_intervalle():
    # Deux intervalles de même largeur. La valeur 1 appartient au premier.
    q = SimpleNamespace(open_lower_bound=False, open_upper_bound=False,
                        lower_bound=0.0, upper_bound=2.0, zero_point=None, cdf_size=3)
    courbe = [(0.0, 0.0), (1.0, 0.25), (2.0, 1.0)]
    assert rejouer.score_courbe(courbe, 1.0, q) == pytest.approx(50 * math.log(0.25 / 0.5))


def test_borne_haute_exacte_reste_dans_la_grille():
    q = SimpleNamespace(open_lower_bound=False, open_upper_bound=False,
                        lower_bound=0.0, upper_bound=2.0, zero_point=None, cdf_size=3)
    courbe = [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0)]
    assert rejouer.score_courbe(courbe, 2.0, q) == pytest.approx(0.0)


def test_colonnes_du_journal_uniques():
    assert len(journal.COLONNES) == len(set(journal.COLONNES)), "Des champs CSV se masquent"


def test_conservation_colonne_inconnue(tmp_path):
    chemin = tmp_path / "journal.csv"
    chemin.write_text("mode,donnee_future\nessai,conserver\n", encoding="utf-8")
    journal.ecrire(chemin, journal.lire(chemin))
    with chemin.open(encoding="utf-8") as fichier:
        assert next(csv.DictReader(fichier)).get("donnee_future") == "conserver"


def test_sous_questions_de_meme_page_isolees(monde, monkeypatch):
    a, b = question_binaire(), question_binaire(2)
    b.id_of_post, b.page_url = a.id_of_post, a.page_url
    assert a.id_of_question != b.id_of_question
    _tournoi(monkeypatch, [a, b])
    assert main.lancer("tournoi") == 0
    lignes = journal.lire(journal.chemin_attente())
    assert len(lignes) == 2
    assert [len(json.loads(r["estimations"])) for r in lignes] == [6, 6]
    cout = sum(float(r["cout total $"]) for r in lignes)
    assert cout == pytest.approx(sum(a[-1] for a in main.compteurs.PAR_MODELE.lignes.values()), abs=1.1e-5)


def test_depot_conserve_apres_reprise_du_commentaire(monde, monkeypatch):
    _tournoi(monkeypatch, [question_binaire()])
    poster = monde.poster

    def refus(url, json=None, **kw):
        if "comment" in url:
            raise RuntimeError("Indisponibilité simulée")
        return poster(url, json=json, **kw)

    monkeypatch.setattr(requests, "post", refus)
    main.lancer("tournoi")
    avant, = journal.lire(journal.chemin_attente())
    assert avant["depot"] == "ok" and avant["a_reposter"]
    monkeypatch.setattr(requests, "post", poster)
    _tournoi(monkeypatch, [question_binaire(already_forecasted=True)])
    assert main.lancer("tournoi") == 0
    apres, = journal.lire(journal.chemin_attente())
    assert not apres["a_reposter"]
    assert sum(a.endswith("/questions/forecast/") for a, _ in monde.envois) == 1
    assert avant["courbe"] and apres["courbe"] == avant["courbe"]
    assert not apres["prevision"].startswith("échec")


def test_reprise_gratuite_si_budget_epuise(monde, monkeypatch):
    _tournoi(monkeypatch, [])
    fin = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    journal.ecrire(journal.chemin_attente(), [
        dict(post="888", a_reposter="Explication fictive", fermeture=fin, depot="ok")
    ])
    monde.compteur = {"usage": 39.99, "limit_remaining": 0.01}
    main.lancer("tournoi")
    assert not monde.appels
    assert sum("comment" in a for a, _ in monde.envois) == 1
    assert not journal.commentaires_a_reposter()


def test_debut_futur_ne_remplace_pas_la_derniere_cloture():
    a, b = serie("A", graine=1), serie("B", graine=2)
    dernier = a.dates[-1]
    debut, fin = dernier + timedelta(days=7), dernier + timedelta(days=14)
    assert donnees.seances_entre(debut, fin) == 5
    future = donnees.resume_paire(a, b, fin, debut)
    immediate = donnees.resume_paire(a, b, fin, dernier)
    # Accepter aussi le repli sans projection si la fenêtre n'est pas gérée.
    assert not future or (future != immediate and str(debut) in future)


@pytest.mark.parametrize("paire", [False, True])
def test_horizon_plus_long_que_l_historique(paire):
    a, b = serie("A", graine=1), serie("B", graine=2)
    fin = a.dates[-1] + timedelta(days=1000)
    if paire:
        texte = donnees.resume_paire(a, b, fin, a.dates[-1])
    else:
        texte = donnees.resume_des_cours(a, fin)
    assert "Direct calculation" not in (texte or "")

