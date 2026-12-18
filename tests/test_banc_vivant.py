"""Banc en direct : choix des marchés, note, et aucune cote montrée au bot."""

import json
from datetime import datetime, timedelta, timezone

import banc_vivant
import reglages
from tests.test_oracle import monde, prevoir, question_binaire  # noqa: F401

MAINTENANT = datetime(2026, 12, 18, tzinfo=timezone.utc)


def marche(**autres):
    m = {
        "id": 7, "question": "Will the Fed cut rates in December?",
        "outcomes": '["Yes","No"]', "outcomePrices": '["0.4","0.6"]',
        "endDate": (MAINTENANT + timedelta(days=4)).isoformat(), "volumeNum": 50000,
    }
    return {**m, **autres}


def test_candidats():
    assert banc_vivant.candidat(marche(), MAINTENANT, set())["cote_marche"] == 0.4
    assert banc_vivant.candidat(marche(outcomePrices='["0.99","0.01"]'), MAINTENANT, set()) is None
    assert banc_vivant.candidat(marche(question="Lakers vs Celtics"), MAINTENANT, set()) is None
    assert banc_vivant.candidat(marche(volumeNum=10), MAINTENANT, set()) is None
    for gag in ("Will England win?", "Will Elon Musk post 340-359 tweets this week?",
                "Will Santa deliver 8 billion gifts?"):
        assert banc_vivant.candidat(marche(question=gag), MAINTENANT, set()) is None
    loin = (MAINTENANT + timedelta(days=30)).isoformat()
    assert banc_vivant.candidat(marche(endDate=loin), MAINTENANT, set()) is None
    assert banc_vivant.candidat(marche(), MAINTENANT, {"7"}) is None


def test_bilan(tmp_path, monkeypatch):
    monkeypatch.setattr(banc_vivant, "FICHIER", tmp_path / "q.jsonl")
    assert "Aucune" in banc_vivant.bilan()
    banc_vivant.ecrire([
        {"id": "1", "prevision": 0.8, "cote_marche": 0.6, "resultat": "yes"},
        {"id": "2", "prevision": 0.3, "cote_marche": 0.5, "resultat": "no"},
        {"id": "3", "prevision": 0.5, "cote_marche": 0.5},
    ])
    texte = banc_vivant.bilan()
    assert texte.startswith("2 questions") and "bot +" in texte


def test_sans_cotes_la_recherche_ne_les_demande_pas(monde, monkeypatch):
    monkeypatch.setattr(reglages, "COTES_DES_MARCHES", False)
    prevoir(question_binaire())
    consignes = [c for m, c in monde.appels if m == reglages.CHERCHEUR]
    assert consignes and not any("Polymarket" in c for c in consignes)
