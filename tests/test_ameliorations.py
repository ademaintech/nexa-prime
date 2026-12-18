"""Corrections du 17/12/2026, sans réseau ni dépense."""

import asyncio

import oracle
import reglages
from tests.test_oracle import (  # noqa: F401  (monde est une fixture)
    CLAUDE,
    GEMINI,
    GPT,
    monde,
    prevoir,
    question_binaire,
    question_choix,
)


def test_recherche_avec_contexte_source_et_marches():
    q = question_binaire(background_info="Contexte important.")
    consigne = oracle.Oracle._consigne_recherche(q, "Find news.")
    assert "Contexte important." in consigne
    assert "resolution criteria name a source" in consigne
    assert "Metaculus" in consigne and "other forecasting" not in consigne


def test_recherche_demande_les_cotes_des_marches(monde):
    prevoir(question_binaire())
    consignes = [c for m, c in monde.appels if m == reglages.CHERCHEUR]
    assert any("Polymarket" in c for c in consignes)


def test_pas_de_resume_inutile(monde):
    prevoir(question_binaire())
    resumes = [
        c for m, c in monde.appels
        if m == reglages.ASSISTANT
        and "structured data" not in c
        and "gather hard data" not in c
    ]
    assert resumes == []


def test_question_deja_tranchee_gardee():
    message = oracle.Oracle()._create_resolved_question_parsing_message()
    assert "DO NOT return" not in message
    assert "still return the final forecast" in message


def test_plancher_par_option(monde):
    monde.probabilites[CLAUDE] = 100
    monde.probabilites[GPT] = 100
    monde.probabilites[GEMINI] = 100
    rapport = prevoir(question_choix())
    probas = [o.probability for o in rapport.prediction.predicted_options]
    assert min(probas) >= 0.0099
