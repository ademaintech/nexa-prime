"""Claude repasse par OpenRouter quand le budget Anthropic est presque épuisé."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).parent.parent


def lancer(tmp_path, contenu, code, cle="faux"):
    """Dans un processus neuf : les réglages se décident au démarrage."""
    chemin = tmp_path / "depenses.json"
    if contenu is not None:
        chemin.write_text(contenu)
    env = {**os.environ, "ANTHROPIC_API_KEY": cle, "ORACLE_COMPTEUR": str(chemin)}
    env.pop("ORACLE_COMPTEUR_NOUVEAU", None)
    sortie = subprocess.run(
        [sys.executable, "-c", code], cwd=RACINE, env=env, text=True,
        capture_output=True, check=True,
    )
    return sortie.stdout.split()


@pytest.mark.parametrize(
    "contenu, cle, direct",
    [
        ('{"anthropic": 12.0, "openai": 8.0}', "faux", True),
        ('{"anthropic": 19.0, "openai": 8.0}', "faux", True),
        ('{"anthropic": 19.01, "openai": 8.0}', "faux", False),
        ('{"anthropic": 25.0, "openai": 8.0}', "faux", False),
        ('{"anthropic": 12.0, "openai": 8.0}', "", False),
        ("abîmé", "faux", True),
        (None, "faux", True),
    ],
)
def test_choix_de_la_cle(tmp_path, contenu, cle, direct):
    code = (
        "import reglages as r; print(r.CLAUDE_EN_DIRECT, r.PREVISIONNISTES[0], "
        "r.CHERCHEUR, r.PREVISIONNISTES[0] in r.PRIX and r.CHERCHEUR in r.PRIX)"
    )
    en_direct, previsionniste, chercheur, prix = lancer(tmp_path, contenu, code, cle)
    debut = "anthropic/" if direct else "openrouter/anthropic/"
    assert en_direct == str(direct) and prix == "True"
    assert previsionniste.startswith(debut) and chercheur.startswith(debut)


def test_relais_reste_en_mode_normal_et_garde_le_total(tmp_path):
    """Le total d'Anthropic survit aux dépenses suivantes, donc le relais aussi."""
    code = """
import budget, reglages
assert reglages.CLAUDE_RELAYE and budget.fournisseurs_utilises() == {"openai", "openrouter"}
directs = {n: m for n, m in budget.lire_le_compteur_direct().items() if n in budget.fournisseurs_utilises()}
b = budget.Budget(25.0, 15.0, directs)
assert b.mode == "normal" and "OpenRouter" in b.en_clair().splitlines()[-1]
budget.COMPTEUR_DIRECT.depense = dict(b.directs)
budget.COMPTEUR_DIRECT.ajouter("openai", 0.5)
print("ok")
"""
    assert lancer(tmp_path, '{"anthropic": 19.3, "openai": 8.0}', code) == ["ok"]
    assert json.loads((tmp_path / "depenses.json").read_text()) == {
        "anthropic": 19.3, "openai": 8.5
    }
