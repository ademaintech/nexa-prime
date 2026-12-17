"""
Le journal des prévisions : une ligne par question et par réveil, avec la
prévision finale, la réponse de chaque IA, les coûts et, plus tard, le résultat.

Il sert à améliorer le bot après coup. Deux fichiers :

- journal.csv (branche « compteur », public) : ce qui peut se montrer.
- attente.csv (cache privé de GitHub Actions) : les prévisions du tournoi tant
  que leur question est ouverte. Le règlement interdit de regarder les
  prévisions du bot sur des questions ouvertes pour le retoucher ; le dépôt est
  public. Elles passent dans journal.csv dès que la question est fermée.

Les essais et répétitions (zone d'entraînement) vont directement dans journal.csv.
"""

from __future__ import annotations

import contextvars
import csv
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import reglages

logger = logging.getLogger(__name__)

# La question en cours, pour savoir à qui compter chaque appel.
question_courante: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "question_courante", default=None
)


def nom_court(modele: str) -> str:
    bas = modele.lower()
    for mot, nom in (("claude", "Claude"), ("gpt", "GPT"), ("gemini", "Gemini")):
        if mot in bas:
            return nom
    return modele.split("/")[-1]


COLONNES_IA = [nom_court(m) for m in reglages.PREVISIONNISTES]
COLONNES = (
    ["date", "mode", "question", "lien", "type", "fermeture", "prevision"]
    + [f"{nom} : réponse" for nom in COLONNES_IA]
    + ["cout recherche $"]
    + [f"{nom} : coût $" for nom in COLONNES_IA]
    + ["cout autres $", "cout total $", "resultat"]
)


def _date(valeur: float) -> str:
    return datetime.fromtimestamp(valeur, tz=timezone.utc).strftime("%Y-%m-%d")


def en_texte(valeur: object, est_une_date: bool = False) -> str:
    """Une prévision en une ligne lisible."""
    if valeur is None:
        return ""
    if isinstance(valeur, (int, float)):
        return f"{valeur * 100:.1f} %"
    options = getattr(valeur, "predicted_options", None)
    if options is not None:
        return " ; ".join(
            f"{o.option_name} {o.probability * 100:.0f} %" for o in options
        )
    percentiles = getattr(valeur, "declared_percentiles", None)
    if percentiles:
        morceaux = []
        for p in percentiles:
            v = _date(p.value) if est_une_date else f"{p.value:.4g}"
            morceaux.append(f"p{round(p.percentile * 100)} {v}")
        return " ; ".join(morceaux)
    return str(valeur)


def finale_lisible(rapport) -> str:
    """« 10.00% chance of value below X » → « p10 X »."""
    import re

    texte = rapport.make_readable_prediction(rapport.prediction)
    morceaux = re.findall(r"([\d.]+)% chance of value below (.+)", texte)
    if not morceaux:
        return " ; ".join(texte.split())
    sortie = []
    for pourcent, valeur in morceaux:
        valeur = valeur.strip().replace(" 00:00:00 UTC", "")
        try:
            valeur = f"{float(valeur):.4g}"
        except ValueError:
            valeur = valeur.replace(" UTC", "")[:10]
        sortie.append(f"p{round(float(pourcent))} {valeur}")
    return " ; ".join(sortie)


@dataclass
class Fiche:
    reponses: dict[str, str] = field(default_factory=dict)  # nom court → texte
    couts: dict[str, float] = field(default_factory=dict)  # modèle → $


@dataclass
class Carnet:
    """Ce que le réveil en cours a noté, question par question."""

    fiches: dict[str, Fiche] = field(default_factory=dict)

    def fiche(self, url: str) -> Fiche:
        return self.fiches.setdefault(url, Fiche())

    def noter_cout(self, modele: str, cout: float) -> None:
        url = question_courante.get()
        if url is None:
            return
        couts = self.fiche(url).couts
        couts[modele] = couts.get(modele, 0.0) + cout

    def noter_reponse(self, url: str, modele: str, texte: str) -> None:
        self.fiche(url).reponses[nom_court(modele)] = texte


CARNET = Carnet()


def ligne(mode: str, question, rapport) -> dict[str, str]:
    """Une ligne du journal pour une question traitée."""
    from forecasting_tools import DateQuestion, ForecastReport

    fiche = CARNET.fiches.get(question.page_url, Fiche())
    est_une_date = isinstance(question, DateQuestion)
    if isinstance(rapport, ForecastReport):
        prevision = en_texte(rapport.prediction, est_une_date)
        if getattr(rapport.prediction, "declared_percentiles", None):
            # La courbe finale a 201 points : on garde les 6 percentiles lisibles.
            prevision = finale_lisible(rapport)
    else:
        prevision = f"échec ({type(rapport).__name__})"
    couts = fiche.couts
    par_ia = {
        nom_court(m): couts.get(m, 0.0) for m in reglages.PREVISIONNISTES
    }
    recherche = couts.get(reglages.CHERCHEUR, 0.0)
    total = sum(couts.values())
    autres = total - recherche - sum(par_ia.values())
    fermeture = question.close_time.isoformat() if question.close_time else ""
    valeurs = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "mode": mode,
        "question": question.question_text,
        "lien": question.page_url,
        "type": type(question).__name__.replace("Question", ""),
        "fermeture": fermeture,
        "prevision": prevision,
        "cout recherche $": f"{recherche:.5f}",
        "cout autres $": f"{autres:.5f}",
        "cout total $": f"{total:.5f}",
        "resultat": "",
    }
    for nom in COLONNES_IA:
        valeurs[f"{nom} : réponse"] = fiche.reponses.get(nom, "")
        valeurs[f"{nom} : coût $"] = f"{par_ia.get(nom, 0.0):.5f}"
    return valeurs


# ------------------------------------------------------------------ fichiers


def chemin_public() -> Path:
    return Path(os.getenv("ORACLE_JOURNAL", "compteur/journal.csv"))


def chemin_attente() -> Path:
    return Path(os.getenv("ORACLE_ATTENTE", "attente/attente.csv"))


def lire(chemin: Path) -> list[dict[str, str]]:
    if not chemin.exists():
        return []
    with chemin.open(encoding="utf-8", newline="") as fichier:
        return [dict(r) for r in csv.DictReader(fichier)]


def ecrire(chemin: Path, lignes: list[dict[str, str]]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    provisoire = chemin.with_suffix(".tmp")
    with provisoire.open("w", encoding="utf-8", newline="") as fichier:
        ecrivain = csv.DictWriter(fichier, fieldnames=COLONNES, extrasaction="ignore")
        ecrivain.writeheader()
        for r in lignes:
            ecrivain.writerow({c: r.get(c, "") for c in COLONNES})
    provisoire.replace(chemin)


def est_fermee(r: dict[str, str], maintenant: datetime) -> bool:
    try:
        return datetime.fromisoformat(r["fermeture"]) <= maintenant
    except (KeyError, ValueError):
        return False


def ranger(mode: str, nouvelles: list[dict[str, str]]) -> None:
    """Ajoute les lignes du réveil, et rend publiques les questions fermées."""
    maintenant = datetime.now(timezone.utc)
    public = lire(chemin_public())
    attente = lire(chemin_attente()) if mode == "tournoi" else []
    if mode == "tournoi":
        attente += nouvelles
    else:
        public += nouvelles
    if mode == "tournoi":
        fermees = [r for r in attente if est_fermee(r, maintenant)]
        attente = [r for r in attente if not est_fermee(r, maintenant)]
        public += fermees
        ecrire(chemin_attente(), attente)
    if public or chemin_public().exists():
        ecrire(chemin_public(), public)


def completer_les_resultats(client, maximum: int = 10) -> None:
    """Ajoute le résultat réel des questions fermées et tranchées."""
    chemin = chemin_public()
    lignes = lire(chemin)
    maintenant = datetime.now(timezone.utc)
    vus: dict[str, str] = {}
    change = False
    for r in lignes:
        if r.get("resultat") or not est_fermee(r, maintenant):
            continue
        lien = r.get("lien", "")
        if lien not in vus:
            if len(vus) >= maximum:
                continue
            try:
                question = client.get_question_by_url(lien)
                vus[lien] = question.resolution_string or ""
            except Exception as erreur:
                logger.warning(f"Résultat illisible pour {lien} : {type(erreur).__name__}")
                vus[lien] = ""
        if vus[lien]:
            r["resultat"] = vus[lien]
            change = True
    if change:
        ecrire(chemin, lignes)
