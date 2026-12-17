"""
Le plafond de dépenses.

Le compteur qui fait foi est celui d'OpenRouter : le total dépensé avec la clé du
bot depuis sa création. Il est relu avant chaque réveil, donc rien n'est à garder
d'un réveil à l'autre, et les essais comptent aussi.

Sans compteur lisible, le bot ne dépense rien.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import requests
from forecasting_tools import GeneralLlm, MonetaryCostManager

import reglages

ADRESSE = "https://openrouter.ai/api/v1/key"


class CompteurIllisible(RuntimeError):
    """OpenRouter n'a pas donné un montant exploitable."""


@dataclass(frozen=True)
class Budget:
    depense: float  # total dépensé avec la clé, en dollars
    reste_cle: float | None  # reste avant la limite de la clé, None si aucune

    @property
    def reste(self) -> float:
        reste = reglages.PLAFOND_DOLLARS - self.depense
        if self.reste_cle is not None:
            reste = min(reste, self.reste_cle)
        return max(reste, 0.0)

    @property
    def questions_possibles(self) -> int:
        """Combien de questions on peut lancer sans risquer de dépasser."""
        return math.floor(self.reste / reglages.RESERVE_PAR_QUESTION)

    def en_clair(self) -> str:
        return (
            f"Dépensé avant ce réveil : {self.depense:.2f} $ "
            f"sur {reglages.PLAFOND_DOLLARS:.2f} $ maximum."
        )


def _montant(valeur: object) -> float:
    if isinstance(valeur, bool) or not isinstance(valeur, (int, float)):
        raise CompteurIllisible("montant absent")
    if not math.isfinite(valeur):
        raise CompteurIllisible("montant invalide")
    return float(valeur)


def lire_le_budget() -> Budget:
    try:
        reponse = requests.get(
            ADRESSE,
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
            timeout=30,
        )
        reponse.raise_for_status()
        donnees = reponse.json()["data"]
        depense = _montant(donnees["usage"])
        reste_cle = donnees["limit_remaining"]
        return Budget(depense, None if reste_cle is None else _montant(reste_cle))
    except CompteurIllisible:
        raise
    except Exception as erreur:
        # Le message d'origine n'est pas repris : il pourrait contenir la clé.
        raise CompteurIllisible(type(erreur).__name__) from None


class LlmPlafonne(GeneralLlm):
    """
    Modèle qui refuse tout nouvel appel une fois la limite du réveil atteinte.
    La bibliothèque compte les dépenses, mais ne bloque pas ces appels elle-même.
    """

    async def _call_litellm(self, prompt):
        MonetaryCostManager.raise_error_if_limit_would_be_reached()
        return await super()._call_litellm(prompt)
