"""Simulation du score : les variantes se rejouent depuis le journal."""

import json

import journal
import main
import rejouer
import reglages
from tests.test_oracle import monde, question_binaire, question_choix, question_nombre, servir  # noqa: F401


def test_rejouer_les_trois_genres(monde, monkeypatch):
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire(), question_choix(), question_nombre()]})
    assert main.lancer("essai") == 0
    lignes = journal.lire(journal.chemin_public())
    resultats = {"Binary": "no", "MultipleChoice": "Blue", "Numeric": "35"}
    for r in lignes:
        r["resultat"] = resultats[r["type"]]
    # Trois copies (liens différents), pour avoir un intervalle de confiance.
    copies = [{**r, "lien": r["lien"] + f"?copie={i}"} for i in range(3) for r in lignes]
    assert rejouer.comparer(copies) .startswith("Aucune")  # essais exclus par défaut
    texte = rejouer.comparer(copies, modes=("essai",))
    assert "Binary : 3 questions" in texte and "médiane" in texte
    assert "MultipleChoice : 3 questions" in texte
    assert "Numeric : 3 questions" in texte and "médiane des courbes" in texte
    # La prévision de production rejouée est bien celle déposée.
    binaire = next(r for r in lignes if r["type"] == "Binary")
    estimations = json.loads(binaire["estimations"])
    rejouee = rejouer.variantes_binaires(estimations)["production : moyenne des cotes, 2-98 %"]
    assert abs(rejouee - json.loads(binaire["courbe"])) < 1e-3


def test_une_question_comptee_une_fois():
    r = {"mode": "tournoi", "depot": "ok", "lien": "x", "type": "Binary", "resultat": "yes",
         "estimations": '[{"modele": "gpt", "valeur": 0.7}]'}
    echec = {**r, "depot": "échec (HTTPError)"}
    assert len(rejouer.retenues([r, r, echec])) == 1


def test_rien_a_rejouer():
    assert "Aucune" in rejouer.comparer([{"type": "Binary", "resultat": "", "estimations": "[]"}])
