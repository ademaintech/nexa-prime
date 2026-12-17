"""Lit banc/consigne.json et lance chaque étape du banc d'essai, dans l'ordre."""

import json
import subprocess
import sys
from pathlib import Path

consigne = json.loads(Path("banc/consigne.json").read_text(encoding="utf-8"))
code = 0
for e in consigne["etapes"]:
    commande = [sys.executable, "banc.py", e["etape"]]
    for cle in ("variante", "questions", "repetitions", "modeles", "plafond", "tournois"):
        if cle in e:
            commande += [f"--{cle}", str(e[cle])]
    print("\n$", " ".join(commande[1:]), flush=True)
    resultat = subprocess.run(commande)
    code = code or resultat.returncode
print("\n" + subprocess.run([sys.executable, "banc_analyse.py"], capture_output=True, text=True).stdout)
sys.exit(code)
