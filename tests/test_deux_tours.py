"""Deuxième tour de recherche et « le nombre d'abord », sans réseau ni dépense."""

import asyncio

import pytest

import budget
import main
import oracle
import reglages
from tests.test_oracle import (  # noqa: F401
    monde,
    prevoir,
    question_binaire,
    question_choix,
    question_date,
    question_nombre,
    servir,
)

TITRE = "## Second round"


@pytest.fixture(autouse=True)
def allumes(monkeypatch):
    """Les deux options sont coupées par défaut : on les allume pour les tester."""
    monkeypatch.setattr(reglages, "DEUXIEME_TOUR", True)
    monkeypatch.setattr(reglages, "NOMBRE_D_ABORD", True)


def recherches(monde):
    return [c for m, c in monde.appels if m == reglages.CHERCHEUR]


def estimations(monde):
    return [c for m, c in monde.appels if m in reglages.PREVISIONNISTES]


def deuxieme(consigne):
    return "First round of research" in consigne


def test_le_deuxieme_tour_lit_le_premier_et_arrive_aux_modeles(monde):
    prevoir(question_binaire())
    seconds = [c for c in recherches(monde) if deuxieme(c)]
    assert len(seconds) == 1 and recherches(monde)[-1] == seconds[0]
    # Il voit les deux recherches, Perplexity et les vraies conditions.
    assert "Some news" in seconds[0] and "Perplexity facts." in seconds[0]
    assert "Resolves Yes\nif it rains." in seconds[0]
    assert len(estimations(monde)) == 6
    assert all(TITRE in c for c in estimations(monde))


def en_panne_au_deuxieme_tour(monde, monkeypatch, agir):
    vrai = monde._texte

    def texte(modele, consigne):
        if modele == reglages.CHERCHEUR and deuxieme(consigne):
            return agir()
        return vrai(modele, consigne)

    monkeypatch.setattr(monde, "_texte", texte)


def test_deuxieme_tour_en_panne_ne_bloque_pas(monde, monkeypatch):
    def panne():
        raise RuntimeError("panne simulée")

    en_panne_au_deuxieme_tour(monde, monkeypatch, panne)
    assert prevoir(question_binaire()).prediction > 0
    assert all("Some news" in c and TITRE not in c for c in estimations(monde))


def test_deuxieme_tour_trop_long_est_abandonne(monde, monkeypatch):
    monkeypatch.setattr(reglages, "DELAI_DEUXIEME_TOUR", 0.05)
    bot = oracle.Oracle()

    class Lent:
        async def invoke(self, _):
            await asyncio.sleep(30)

    monkeypatch.setattr(bot, "get_llm", lambda *a, **k: Lent())
    texte = asyncio.run(bot._deuxieme_tour(question_binaire(), "premier"))
    assert texte == "premier"


def test_deuxieme_tour_se_coupe(monde, monkeypatch):
    monkeypatch.setattr(reglages, "DEUXIEME_TOUR", False)
    prevoir(question_binaire())
    assert len(recherches(monde)) == 2


def test_pas_de_deuxieme_tour_en_mode_economique(monde, monkeypatch):
    monkeypatch.setattr(
        reglages, "ORDRE_DES_ESTIMATIONS", reglages.ORDRE_DES_ESTIMATIONS
    )
    monde.compteur = {"usage": 39.5, "limit_remaining": None}
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    main.lancer("essai")
    assert budget.lire_le_budget().mode == "economique"
    assert len(recherches(monde)) == 2


def test_sans_cotes_le_deuxieme_tour_ne_les_donne_pas(monde, monkeypatch):
    monkeypatch.setattr(reglages, "COTES_DES_MARCHES", False)
    prevoir(question_binaire())
    second = next(c for c in recherches(monde) if deuxieme(c))
    assert "Do not report prediction market" in second


def test_le_nombre_d_abord_avant_la_reponse_finale(monde):
    """Casse si la bibliothèque change la fin de sa consigne oui/non."""
    prevoir(question_binaire())
    for c in estimations(monde):
        assert c.count("forecast that quantity first") == 1
        assert c.index("forecast that quantity first") < c.index(
            oracle.FIN_CONSIGNE_BINAIRE
        )
        assert c.rstrip().endswith('"Probability: ZZ%", 0-100')


def test_le_nombre_d_abord_se_coupe_et_ne_touche_que_le_oui_non(monde, monkeypatch):
    for q in (question_choix(), question_nombre(), question_date()):
        prevoir(q)
    monkeypatch.setattr(reglages, "NOMBRE_D_ABORD", False)
    prevoir(question_binaire())
    assert estimations(monde)
    assert not any("forecast that quantity first" in c for c in estimations(monde))
