"""
Le plafond de dépenses.

Le compteur qui fait foi est celui d'OpenRouter : le total dépensé avec la clé du
bot depuis sa création. Il est relu avant chaque réveil, donc rien n'est à garder
d'un réveil à l'autre, et les essais comptent aussi.

Anthropic et OpenAI n'ont pas de compteur lisible avec une clé ordinaire : le
bot compte lui-même ce qu'il y dépense (jetons x prix, plus les recherches web)
et garde le total dans un petit fichier, que GitHub enregistre dans la branche
« compteur » du dépôt après chaque réveil. Le fichier est réécrit après chaque
appel, pour ne rien perdre si le réveil est interrompu.

Sans compteur lisible, le bot ne dépense rien.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import requests
from forecasting_tools import GeneralLlm, MonetaryCostManager

import journal
import reglages

ADRESSE = "https://openrouter.ai/api/v1/key"


class CompteurIllisible(RuntimeError):
    """Un compteur de dépenses n'a pas donné un montant exploitable."""


class PlafondFournisseurAtteint(RuntimeError):
    """Le plafond d'Anthropic ou d'OpenAI est atteint : plus aucun appel."""


def fournisseur(modele: str) -> str:
    """« anthropic/claude-… » → « anthropic »."""
    return modele.split("/", 1)[0]


def fournisseurs_utilises() -> set[str]:
    modeles = [
        *reglages.PREVISIONNISTES,
        reglages.CHERCHEUR,
        reglages.ASSISTANT,
    ]
    if reglages.CHERCHEUR_PERPLEXITY:
        modeles.append(reglages.CHERCHEUR_PERPLEXITY)
    if reglages.CHERCHEUR_GPT:
        modeles.append(reglages.CHERCHEUR_GPT)
    return {fournisseur(m) for m in modeles}


def chemin_du_compteur() -> Path:
    return Path(os.getenv("ORACLE_COMPTEUR", "compteur/depenses.json"))


def lire_le_compteur_direct() -> dict[str, float]:
    """Ce qui a déjà été dépensé chez Anthropic et OpenAI, d'après le fichier."""
    chemin = chemin_du_compteur()
    if not chemin.exists():
        # Absent la toute première fois seulement : le réveil le signale alors.
        if os.getenv("ORACLE_COMPTEUR_NOUVEAU", "").strip().lower() == "oui":
            return {nom: 0.0 for nom in reglages.PLAFONDS_DIRECTS}
        raise CompteurIllisible("fichier des dépenses absent")
    try:
        donnees = json.loads(chemin.read_text(encoding="utf-8"))
    except Exception as erreur:
        raise CompteurIllisible(f"fichier des dépenses illisible ({type(erreur).__name__})")
    if not isinstance(donnees, dict):
        raise CompteurIllisible("fichier des dépenses illisible")
    return {
        nom: _montant(donnees.get(nom, 0.0)) for nom in reglages.PLAFONDS_DIRECTS
    }


@dataclass
class CompteurDirect:
    """Dépenses chez Anthropic et OpenAI, mises à jour après chaque appel."""

    depense: dict[str, float] = field(default_factory=dict)

    def bloque(self, nom: str) -> bool:
        plafond = reglages.PLAFONDS_DIRECTS.get(nom)
        return plafond is not None and self.depense.get(nom, 0.0) >= plafond

    def ajouter(self, nom: str, montant: float) -> None:
        if nom not in reglages.PLAFONDS_DIRECTS:
            return
        self.depense[nom] = self.depense.get(nom, 0.0) + montant
        # Un fournisseur plus utilisé (Anthropic relayé par OpenRouter) garde son
        # total dans le fichier : sinon son compteur repartirait de zéro.
        try:
            tout = {**lire_le_compteur_direct(), **self.depense}
        except CompteurIllisible:
            tout = self.depense
        chemin = chemin_du_compteur()
        chemin.parent.mkdir(parents=True, exist_ok=True)
        provisoire = chemin.with_suffix(".tmp")
        provisoire.write_text(
            json.dumps({k: round(v, 6) for k, v in tout.items()}, indent=1),
            encoding="utf-8",
        )
        provisoire.replace(chemin)


# Le compteur du réveil en cours. Rempli par main.lancer().
COMPTEUR_DIRECT = CompteurDirect()


@dataclass
class ParModele:
    """Appels, jetons, recherches web et coût de chaque modèle pendant le réveil."""

    lignes: dict[str, list[float]] = field(default_factory=dict)

    def noter(self, modele: str, reponse: object, cout: float) -> None:
        usage = getattr(reponse, "usage", None)
        ligne = self.lignes.setdefault(modele, [0, 0, 0, 0, 0.0])
        ligne[0] += 1
        ligne[1] += getattr(usage, "prompt_tokens", 0) or 0
        ligne[2] += getattr(usage, "completion_tokens", 0) or 0
        ligne[3] += _recherches(usage)
        ligne[4] += cout

    def en_clair(self) -> list[str]:
        if not self.lignes:
            return []
        lignes = ["", "Par modèle (appels, jetons lus, jetons écrits, recherches web, coût calculé) :"]
        for modele, (n, lus, ecrits, recherches, cout) in sorted(
            self.lignes.items(), key=lambda kv: -kv[1][4]
        ):
            lignes.append(
                f"- {modele} : {n:.0f} appels, {lus:.0f} lus, {ecrits:.0f} écrits, "
                f"{recherches:.0f} recherches, {cout:.3f} $"
            )
        return lignes


PAR_MODELE = ParModele()


def _recherches(usage: object) -> int:
    outils = getattr(usage, "server_tool_use", None)
    if isinstance(outils, dict):
        return outils.get("web_search_requests") or 0
    return getattr(outils, "web_search_requests", 0) or 0


def _cout_annonce(usage: object) -> float | None:
    """Coût facturé, quand OpenRouter le renvoie avec la réponse (usage.cost)."""
    cout = usage.get("cost") if isinstance(usage, dict) else getattr(usage, "cost", None)
    if isinstance(cout, bool) or not isinstance(cout, (int, float)):
        return None
    return float(cout) if math.isfinite(cout) and cout >= 0 else None


def cout_d_un_appel(modele: str, reponse: object) -> float:
    """Le coût facturé si OpenRouter le donne, sinon jetons x prix + recherches."""
    usage = getattr(reponse, "usage", None)
    annonce = _cout_annonce(usage)
    if annonce is not None:
        return annonce
    entree, sortie = reglages.PRIX.get(modele, (0.0, 0.0))
    lus = getattr(usage, "prompt_tokens", 0) or 0
    ecrits = getattr(usage, "completion_tokens", 0) or 0
    recherches = _recherches(usage)
    return (
        lus * entree / 1e6
        + ecrits * sortie / 1e6
        + recherches * reglages.PRIX_RECHERCHE_WEB
    )


@dataclass(frozen=True)
class Budget:
    depense: float  # total dépensé avec la clé OpenRouter, en dollars
    reste_cle: float | None  # reste avant la limite de la clé, None si aucune
    directs: dict[str, float] = field(default_factory=dict)  # Anthropic, OpenAI

    @property
    def reste(self) -> float:
        """Reste sur OpenRouter."""
        reste = reglages.PLAFOND_DOLLARS - self.depense
        if self.reste_cle is not None:
            reste = min(reste, self.reste_cle)
        return max(reste, 0.0)

    def reste_direct(self, nom: str) -> float:
        return max(reglages.PLAFONDS_DIRECTS[nom] - self.directs.get(nom, 0.0), 0.0)

    @property
    def reste_total(self) -> float:
        return self.reste + sum(self.reste_direct(nom) for nom in self.directs)

    @property
    def questions_possibles(self) -> int:
        """Combien de questions on peut lancer sans risquer de dépasser,
        chez le fournisseur le plus près de son plafond."""
        restes = [self.reste, *(self.reste_direct(nom) for nom in self.directs)]
        return math.floor(min(restes) / reglages.RESERVE_PAR_QUESTION)

    def previsionniste_eco(self) -> int | None:
        """Indice du prévisionniste payé hors OpenRouter qui a encore de quoi
        travailler, pour le mode économique ; None s'il n'y en a pas."""
        # GPT d'abord (son budget OpenAI est le moins entamé), puis Claude s'il
        # passe en direct par la clé Anthropic.
        ordre = sorted(
            enumerate(reglages.PREVISIONNISTES),
            key=lambda paire: fournisseur(paire[1]) != "openai",
        )
        for i, modele in ordre:
            nom = fournisseur(modele)
            if nom in self.directs and self.reste_direct(nom) >= reglages.RESERVE_PAR_QUESTION:
                return i
        return None

    @property
    def mode(self) -> str:
        """normal, economique (OpenRouter presque à sec) ou arret."""
        if self.questions_possibles >= 1:
            return "normal"
        if self.previsionniste_eco() is not None and self.reste >= reglages.RESERVE_ECO_OPENROUTER:
            return "economique"
        return "arret"

    @property
    def questions_possibles_eco(self) -> int:
        i = self.previsionniste_eco()
        if i is None:
            return 0
        nom = fournisseur(reglages.PREVISIONNISTES[i])
        return min(
            math.floor(self.reste / reglages.RESERVE_ECO_OPENROUTER),
            math.floor(self.reste_direct(nom) / reglages.RESERVE_PAR_QUESTION),
        )

    def alertes(self) -> list[str]:
        sortie = []
        restes = {"OpenRouter": self.reste, **{n: self.reste_direct(n) for n in self.directs}}
        for nom, reste in restes.items():
            if reste < reglages.ALERTE_DOLLARS:
                sortie.append(f"⚠️ Budget {nom} presque épuisé : il reste {reste:.2f} $.")
        if self.mode == "economique":
            sortie.append(
                "⚠️ Mode économique : OpenRouter est presque à sec, seul GPT estime "
                "(payé chez OpenAI), pour ne rater aucune question."
            )
        return sortie

    def en_clair(self) -> str:
        lignes = [
            f"Dépensé avant ce réveil : {self.depense:.2f} $ "
            f"sur {reglages.PLAFOND_DOLLARS:.2f} $ maximum (OpenRouter)."
        ]
        for nom, depense in self.directs.items():
            lignes.append(
                f"Dépensé avant ce réveil : {depense:.2f} $ sur "
                f"{reglages.PLAFONDS_DIRECTS[nom]:.2f} $ maximum ({nom})."
            )
        if reglages.CLAUDE_RELAYE:
            lignes.append(
                "Budget Anthropic presque épuisé : Claude passe par OpenRouter."
            )
        return "\n".join(lignes)


def _montant(valeur: object) -> float:
    if isinstance(valeur, bool) or not isinstance(valeur, (int, float)):
        raise CompteurIllisible("montant absent")
    if not math.isfinite(valeur):
        raise CompteurIllisible("montant invalide")
    return float(valeur)


def lire_le_budget() -> Budget:
    directs = {
        nom: montant
        for nom, montant in lire_le_compteur_direct().items()
        if nom in fournisseurs_utilises()
    }
    if "openrouter" not in fournisseurs_utilises():
        return Budget(0.0, None, directs)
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
        return Budget(
            depense, None if reste_cle is None else _montant(reste_cle), directs
        )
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

    # Nom dans les bilans, quand un même modèle a deux rôles.
    nom_au_bilan: str | None = None

    async def _call_litellm(self, prompt):
        MonetaryCostManager.raise_error_if_limit_would_be_reached()
        nom = fournisseur(self.model)
        if COMPTEUR_DIRECT.bloque(nom):
            raise PlafondFournisseurAtteint(f"Plafond {nom} atteint")
        reponse = await super()._call_litellm(prompt)
        cout = cout_d_un_appel(self.model, reponse)
        PAR_MODELE.noter(self.nom_au_bilan or self.model, reponse, cout)
        journal.CARNET.noter_cout(self.nom_au_bilan or self.model, cout)
        COMPTEUR_DIRECT.ajouter(nom, cout)
        return reponse


class LlmRechercheGPT(LlmPlafonne):
    """GPT avec la recherche web d'OpenAI (API « Responses »)."""

    nom_au_bilan = reglages.NOM_RECHERCHE_GPT

    def __init__(self, model: str, **kwargs) -> None:
        super().__init__(model=model, responses_api=True, **kwargs)

    def _normalize_response(self, raw_response, model_response):
        """
        La bibliothèque ne garde ni le nombre de recherches, payées à part, ni
        les textes après le premier. On rétablit les deux.
        """
        reponse = super()._normalize_response(raw_response, model_response)
        textes = [c.message.content for c in reponse.choices if c.message.content]
        if textes:
            reponse.choices = reponse.choices[:1]
            reponse.choices[0].message.content = "\n\n".join(textes)
        reponse.usage.server_tool_use = {
            "web_search_requests": sum(map(_est_une_recherche, raw_response.output))
        }
        return reponse


def _est_une_recherche(element: object) -> bool:
    """
    OpenAI ne dit pas si ouvrir une page déjà trouvée est facturé : on le compte
    aussi, pour surestimer la dépense plutôt que l'inverse.
    """
    genre = element.get("type") if isinstance(element, dict) else getattr(element, "type", None)
    return genre == "web_search_call"
