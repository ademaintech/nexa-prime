"""Troisième recherche, par Perplexity, sans réseau ni dépense."""

import pytest

import budget
import reglages
from tests.test_oracle import monde, prevoir, question_binaire  # noqa: F401

PERPLEXITY = reglages.CHERCHEUR_PERPLEXITY


def consignes(monde, modeles):
    return [c for m, c in monde.appels if m in modeles]


def test_une_recherche_par_openrouter_transmise_a_chaque_estimation(monde):
    prevoir(question_binaire())
    assert budget.fournisseur(PERPLEXITY) == "openrouter"
    recherches = consignes(monde, [PERPLEXITY])
    assert len(recherches) == 1
    assert "Resolves Yes\nif it rains." in recherches[0]
    estimations = consignes(monde, reglages.PREVISIONNISTES)
    assert len(estimations) == 6
    assert all("Perplexity facts." in c for c in estimations)


def test_perplexity_en_panne_ne_bloque_pas(monde):
    monde.pannes.add(PERPLEXITY)
    assert prevoir(question_binaire()).prediction > 0
    estimations = consignes(monde, reglages.PREVISIONNISTES)
    assert all("Some news" in c and "(Perplexity)" not in c for c in estimations)


def test_perplexity_seul_ne_suffit_pas(monde):
    monde.pannes.add(reglages.CHERCHEUR)
    with pytest.raises(Exception, match="recherches web"):
        prevoir(question_binaire())


def test_perplexity_se_coupe(monde, monkeypatch):
    monkeypatch.setattr(reglages, "CHERCHEUR_PERPLEXITY", None)
    assert prevoir(question_binaire()).prediction > 0
    assert consignes(monde, [PERPLEXITY]) == []


def test_sans_cotes_perplexity_ne_les_donne_pas(monde, monkeypatch):
    monkeypatch.setattr(reglages, "COTES_DES_MARCHES", False)
    prevoir(question_binaire())
    assert "Do not report prediction market" in consignes(monde, [PERPLEXITY])[0]
