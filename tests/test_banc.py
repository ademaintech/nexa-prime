"""
Banc d'essai, sans réseau ni dépense : de faux modèles répondent.
"""

import asyncio
import json
from datetime import datetime, timezone

import pytest

import banc
import banc_analyse
import reglages
from tests.test_oracle import (  # noqa: F401  (monde est une fixture)
    CLAUDE,
    GEMINI,
    GPT,
    monde,
    question_binaire,
    question_choix,
    question_nombre,
)

OUVERTURE = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
OPUS = banc.REMPLACEMENTS["opus"][0]


@pytest.fixture
def dossier(monde, tmp_path, monkeypatch):
    monde.probabilites[OPUS] = 25
    d = tmp_path / "banc"
    monkeypatch.setattr(banc, "DOSSIER", d)
    monkeypatch.setattr(banc, "FICHIER_QUESTIONS", d / "questions.json")
    oui = question_binaire(11, open_time=OUVERTURE, resolution_string="yes")
    non = question_binaire(12, open_time=OUVERTURE, resolution_string="no")
    choix = question_choix()
    choix.open_time, choix.resolution_string = OUVERTURE, "Blue"
    nombre = question_nombre()
    nombre.open_time, nombre.resolution_string = OUVERTURE, "33"
    lignes = [
        {"type": banc.type_de(q), "question": q.to_json()}
        for q in (oui, non, choix, nombre)
    ]
    d.mkdir()
    (d / "questions.json").write_text(json.dumps(lignes), encoding="utf-8")
    return d


def lignes(d, variante):
    texte = (d / "resultats" / f"{variante}.jsonl").read_text(encoding="utf-8")
    return [json.loads(l) for l in texte.splitlines()]


def test_date_de_l_epoque_et_aucune_recherche(dossier, monde):
    asyncio.run(banc.estimer("actuel", 4, 1, [0, 1, 2]))
    consignes = [c for m, c in monde.appels if m in reglages.PREVISIONNISTES]
    assert consignes and all("Today is 2026-10-15" in c for c in consignes)
    assert all(banc.AUCUNE_RECHERCHE in c for c in consignes)
    assert reglages.CHERCHEUR not in {m for m, _ in monde.appels}
    resultats = lignes(dossier, "actuel")
    assert len(resultats) == 12 and all(r["prevision"] is not None for r in resultats)
    assert {r["modele"] for r in resultats} == {CLAUDE, GPT, GEMINI}


def test_reprend_sans_refaire_ce_qui_est_fait(dossier, monde):
    asyncio.run(banc.estimer("actuel", 2, 1, [0, 1, 2]))
    avant = len(monde.appels)
    asyncio.run(banc.estimer("actuel", 2, 1, [0, 1, 2]))
    assert len(monde.appels) == avant


def test_variante_forte_demande_le_raisonnement_eleve():
    bot = banc.creer_le_bot("fort")
    gpt = bot._llms["forecaster_2"].litellm_kwargs
    claude = bot._llms["forecaster_1"].litellm_kwargs
    assert gpt["reasoning_effort"] == "high"
    if reglages.CLAUDE_EN_DIRECT:
        assert claude["reasoning_effort"] == "high"
    else:
        assert claude["extra_body"]["reasoning"]["effort"] == "high"
    actuel = banc.creer_le_bot("actuel")._llms["forecaster_2"].litellm_kwargs
    assert "reasoning_effort" not in actuel


def test_scores_et_analyse(dossier, monde):
    asyncio.run(banc.estimer("actuel", 4, 1, [0, 1, 2]))
    asyncio.run(banc.estimer("opus", 4, 1, [0]))
    assert {r["modele"] for r in lignes(dossier, "opus")} == {OPUS}
    texte = banc_analyse.main(dossier)
    assert "Référence" in texte
    assert "opus | 3 modèles | 1 rép. | médiane | bornes 1-99" in texte
    # Médiane de 20/30/70 % = 30 % sur « oui » : score baseline négatif.
    q = {q.id_of_question: q for q in banc.charger_les_questions()}
    assert banc.scorer(q[1011], 0.3) == pytest.approx(100 * (1 + __import__("math").log2(0.3)))
    assert banc.scorer(q[1012], 0.3) > 0


def test_score_binaire_et_continu():
    assert banc.score_binaire(0.5, True) == pytest.approx(0)
    assert banc.score_binaire(1.0, True) == pytest.approx(100, abs=0.1)
    q = question_nombre()
    uniforme = [[i / 2, (i / 200) * 0.95] for i in range(201)]
    assert banc.score_continu(uniforme, 33, q) == pytest.approx(0, abs=0.5)
