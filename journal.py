"""
Le journal des prévisions : une ligne par question et par réveil, avec la
prévision finale, la réponse de chaque IA, les coûts et, plus tard, le résultat.

Il sert à améliorer le bot après coup. Deux fichiers :

- journal.csv (branche « compteur », public) : ce qui peut se montrer.
- attente.csv (cache privé de GitHub Actions) : les prévisions du tournoi tant
  que leur question est ouverte. Le règlement interdit de regarder les
  prévisions du bot sur des questions ouvertes pour le retoucher ; le dépôt est
  public. Elles passent dans journal.csv dès que la question est fermée.
  Le fichier est chiffré (clé tirée du jeton Metaculus, déjà secret) : même
  si quelqu'un récupérait le cache, il ne lirait rien.

Les essais et répétitions (zone d'entraînement) vont directement dans journal.csv.
"""

from __future__ import annotations

import contextvars
import csv
import io
import json
import logging
import os
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import reglages

logger = logging.getLogger(__name__)

# La question en cours, pour savoir à qui compter chaque appel.
question_courante: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "question_courante", default=None
)


def cle(question) -> str:
    """Une question = une fiche. Les sous-questions d'un groupe partagent la
    même page : on les distingue par leur identifiant."""
    numero = getattr(question, "id_of_question", None)
    return f"{question.page_url}#{numero}" if numero is not None else question.page_url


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
    # Pour rejouer le score après coup : chaque estimation complète, la
    # prévision finale complète, la compétition, la version du code, et si le
    # dépôt et le commentaire ont bien été acceptés par Metaculus.
    + ["tournoi", "version", "estimations", "courbe", "depot", "commentaire", "question_json"]
    # Privé (attente.csv seulement) : de quoi reposter un commentaire refusé.
    + ["post", "a_reposter"]
)
PRIVEES = ("a_reposter",)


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


def en_donnees(valeur: object) -> object:
    """Une prévision complète, en données JSON (pour rejouer le score)."""
    if valeur is None:
        return None
    if isinstance(valeur, (int, float)):
        return round(float(valeur), 5)
    options = getattr(valeur, "predicted_options", None)
    if options is not None:
        return {o.option_name: round(o.probability, 5) for o in options}
    percentiles = getattr(valeur, "declared_percentiles", None)
    if percentiles:
        return [[round(p.percentile, 4), p.value] for p in percentiles]
    return str(valeur)


GARDES = (
    "question_type", "id_of_question", "id_of_post", "page_url", "question_text",
    "options", "lower_bound", "upper_bound", "open_lower_bound", "open_upper_bound",
    "zero_point", "cdf_size", "nominal_lower_bound", "nominal_upper_bound",
    "close_time", "scheduled_resolution_time", "tournament_slugs", "question_weight",
)


def question_en_donnees(question) -> str:
    """Ce qu'il faut pour rebâtir la question et rejouer le score (bornes…)."""
    try:
        d = question.to_json()
    except Exception:  # noqa: BLE001
        return ""
    return json.dumps({k: v for k, v in d.items() if k in GARDES}, ensure_ascii=False, default=str)


def courbe_finale(prediction: object) -> object:
    """La prévision déposée : probabilité, options, ou les 201 points de la courbe."""
    try:
        cdf = prediction.get_cdf()  # type: ignore[union-attr]
    except AttributeError:
        return en_donnees(prediction)
    return [[round(p.percentile, 5), p.value] for p in cdf]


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
    reponses: dict[str, list[str]] = field(default_factory=dict)  # nom court → textes
    couts: dict[str, float] = field(default_factory=dict)  # modèle → $
    estimations: list[dict] = field(default_factory=list)  # chaque estimation complète
    depot: str = ""
    commentaire: str = ""
    post: str = ""
    a_reposter: str = ""
    deposee: object = None  # la valeur acceptée par Metaculus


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

    def noter_reponse(
        self, url: str, modele: str, texte: str, valeur: object = None
    ) -> None:
        fiche = self.fiche(url)
        fiche.reponses.setdefault(nom_court(modele), []).append(texte)
        fiche.estimations.append(
            {"modele": modele, "appel": len(fiche.estimations) + 1,
             "valeur": en_donnees(valeur)}
        )


CARNET = Carnet()


def ligne(mode: str, question, rapport) -> dict[str, str]:
    """Une ligne du journal pour une question traitée."""
    from forecasting_tools import DateQuestion, ForecastReport

    fiche = CARNET.fiches.get(cle(question), Fiche())
    est_une_date = isinstance(question, DateQuestion)
    if isinstance(rapport, ForecastReport):
        prevision = en_texte(rapport.prediction, est_une_date)
        if getattr(rapport.prediction, "declared_percentiles", None):
            # La courbe finale a 201 points : on garde les 6 percentiles lisibles.
            prevision = finale_lisible(rapport)
    elif fiche.depot == "ok" and fiche.deposee is not None:
        # Prévision acceptée, commentaire refusé : la prévision compte, on la garde.
        deposee = fiche.deposee
        prevision = (
            en_texte(deposee) if isinstance(deposee, (int, float))
            else "déposée (voir courbe)"
        )
    else:
        prevision = f"échec ({type(rapport).__name__})"
    if isinstance(rapport, ForecastReport):
        courbe = courbe_finale(rapport.prediction)
    elif fiche.depot == "ok" and fiche.deposee is not None:
        courbe = fiche.deposee
    else:
        courbe = None
    couts = fiche.couts
    par_ia = {
        nom_court(m): couts.get(m, 0.0) for m in reglages.PREVISIONNISTES
    }
    recherche = couts.get(reglages.CHERCHEUR, 0.0) + couts.get(
        reglages.CHERCHEUR_PERPLEXITY, 0.0
    ) + couts.get(reglages.NOM_RECHERCHE_GPT, 0.0)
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
        "tournoi": ",".join(getattr(question, "tournament_slugs", None) or []),
        "version": os.getenv("GITHUB_SHA", "")[:7],
        "estimations": json.dumps(fiche.estimations, ensure_ascii=False),
        "courbe": json.dumps(courbe) if courbe is not None else "",
        "depot": fiche.depot,
        "commentaire": fiche.commentaire,
        "question_json": question_en_donnees(question),
        "post": fiche.post,
        "a_reposter": fiche.a_reposter,
    }
    for nom in COLONNES_IA:
        valeurs[f"{nom} : réponse"] = " | ".join(fiche.reponses.get(nom, []))
        valeurs[f"{nom} : coût $"] = f"{par_ia.get(nom, 0.0):.5f}"
    return valeurs


# ------------------------------------------------------------------ fichiers


def chemin_public() -> Path:
    return Path(os.getenv("ORACLE_JOURNAL", "compteur/journal.csv"))


def chemin_attente() -> Path:
    return Path(os.getenv("ORACLE_ATTENTE", "attente/attente.csv"))


def _cle_attente() -> bytes | None:
    """Clé de chiffrement du cache des prévisions en attente.

    Dérivée du jeton Metaculus (déjà secret dans GitHub) : rien de nouveau à
    garder. Sans jeton (tests, poste local), le fichier reste en clair.
    """
    secret = os.getenv("ORACLE_CLE") or os.getenv("METACULUS_TOKEN")
    if not secret:
        return None
    import base64
    import hashlib

    brut = hashlib.sha256(("nexa-prime/attente/" + secret).encode()).digest()
    return base64.urlsafe_b64encode(brut)


def _chiffre(chemin: Path) -> bool:
    return chemin.resolve() == chemin_attente().resolve() and _cle_attente() is not None


def _lire_texte(chemin: Path) -> str:
    brut = chemin.read_bytes()
    if _chiffre(chemin) and not brut.lstrip().startswith(COLONNES[0].encode()):
        from cryptography.fernet import Fernet

        return Fernet(_cle_attente()).decrypt(brut).decode("utf-8")
    # Ancien fichier en clair : relu tel quel, il sera chiffré à la prochaine écriture.
    return brut.decode("utf-8")


def lire(chemin: Path) -> list[dict[str, str]]:
    if not chemin.exists():
        return []
    texte = _lire_texte(chemin)
    return [dict(r) for r in csv.DictReader(io.StringIO(texte, newline=""))]


def ecrire(chemin: Path, lignes: list[dict[str, str]]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    provisoire = chemin.with_suffix(".tmp")
    tampon = io.StringIO(newline="")
    # Les colonnes inconnues (écrites par une version plus récente) sont
    # gardées : une ancienne version ne doit jamais effacer de données.
    colonnes = list(COLONNES)
    for r in lignes:
        colonnes += [c for c in r if c and c not in colonnes]
    ecrivain = csv.DictWriter(tampon, fieldnames=colonnes, extrasaction="ignore")
    ecrivain.writeheader()
    for r in lignes:
        ecrivain.writerow({c: r.get(c, "") or "" for c in colonnes})
    donnees = tampon.getvalue().encode("utf-8")
    if _chiffre(chemin):
        from cryptography.fernet import Fernet

        donnees = Fernet(_cle_attente()).encrypt(donnees)
    provisoire.write_bytes(donnees)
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
        public += [{**r, **{c: "" for c in PRIVEES}} for r in nouvelles]
    if mode == "tournoi":
        fermees = [r for r in attente if est_fermee(r, maintenant)]
        attente = [r for r in attente if not est_fermee(r, maintenant)]
        public += [{**r, **{c: "" for c in PRIVEES}} for r in fermees]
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
    # Au hasard parmi les liens en attente : dix questions lentes à trancher ne
    # bloquent pas les suivantes.
    en_attente = sorted(
        {r.get("lien", "") for r in lignes if not r.get("resultat") and est_fermee(r, maintenant)}
    )
    a_voir = set(random.sample(en_attente, min(maximum, len(en_attente))))
    for r in lignes:
        if r.get("resultat") or not est_fermee(r, maintenant):
            continue
        lien = r.get("lien", "")
        if lien not in a_voir:
            continue
        if lien not in vus:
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


def commentaires_a_reposter() -> list[dict[str, str]]:
    """Questions du tournoi dont la prévision est passée mais pas le commentaire."""
    maintenant = datetime.now(timezone.utc)
    return [
        r for r in lire(chemin_attente())
        if r.get("a_reposter") and r.get("post") and not est_fermee(r, maintenant)
    ]


def commentaire_repose(post: str) -> None:
    lignes = lire(chemin_attente())
    for r in lignes:
        if r.get("post") == post and r.get("a_reposter"):
            r["a_reposter"] = ""
            r["commentaire"] = "ok (reposté)"
    ecrire(chemin_attente(), lignes)
