"""
Rejoue le bot sur des questions du tournoi déjà RÉSOLUES, recherche comprise,
sans que la réponse puisse fuiter.

  python banc_passe.py chercher --plafond 0.5    dossiers d'époque (archives)
  python banc_passe.py estimer  --plafond 4.5    les 6 estimations du bot
  python banc_passe.py estimer --apres --plafond 2    pareil, avec les améliorations

La recherche web du bot ne sait pas s'arrêter à une date : elle donnerait la
réponse. On la remplace par des sources qui, elles, ont une date vérifiable, et
on ne garde que ce qui est antérieur à l'ouverture de la question :
- titres de presse (Google News), date de parution contrôlée un par un ;
- Wikipédia, version de la page telle qu'elle était ce jour-là ;
- la source officielle, copie de la Wayback Machine d'avant ce jour-là ;
- cours de Bourse et séries FRED coupés à cette date ; cotes Polymarket d'alors.
Le même assistant (Claude Haiku) en fait le rapport, avec les consignes du bot.
Tout le reste (modèles, consignes, nombre d'estimations, combinaison) est le bot
de production, sans changement. Rien n'est publié ; les réponses ne sont pas ici.
"""
from __future__ import annotations

import argparse
import asyncio
import contextvars
import html
import json
import logging
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx
from forecasting_tools import (
    BinaryQuestion, ForecastReport, MonetaryCostManager, MultipleChoiceQuestion, NumericQuestion,
)
from forecasting_tools.data_models.questions import DiscreteQuestion

import banc
import budget as compteurs
import donnees
import journal
import reglages
from budget import LlmPlafonne, lire_le_budget
from oracle import ClientLectureSeule, Oracle

DOSSIER = Path("banc-donnees/passe")
CLASSES = {c.__name__: c for c in (BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DiscreteQuestion)}
UA = {"User-Agent": "Mozilla/5.0 (forecasting research bot)"}
quand: contextvars.ContextVar[datetime] = contextvars.ContextVar("quand")
marques: contextvars.ContextVar[dict] = contextvars.ContextVar("marques")
RESEAU = asyncio.Semaphore(8)


def questions() -> list:
    choix = json.loads(Path("banc/passe_questions.json").read_text(encoding="utf-8"))
    brutes = {str(r["question"]["id"]): r for r in json.loads((DOSSIER / "resolues.json").read_text(encoding="utf-8"))
              if r["tournoi"] != "public"}
    sortie = []
    for numero, (_, criteres) in choix.items():
        r = brutes[numero]
        q = CLASSES[r["classe"]].from_json(r["json"])
        q.resolution_criteria = criteres
        sortie.append(q)
    return sortie


########################## Sources datées ##########################


async def lire(client, url, **params):
    async with RESEAU:
        for essai in range(3):
            try:
                r = await client.get(url, params=params or None, timeout=20)
                if r.status_code == 200:
                    return r
                if r.status_code == 404:
                    return None
            except httpx.HTTPError:
                pass
            await asyncio.sleep(3 * (essai + 1))
    print("source muette :", url[:90])
    return None


def date_sure(date: datetime, fin: datetime) -> bool:
    """Un titre n'est gardé que s'il est paru la veille au plus tard, et si sa
    date reste antérieure en inversant jour et mois : certains sites datent
    « 10/12 » un article du 10 décembre, que Google classe au 12 octobre."""
    if date.date() >= fin.date():
        return False
    try:
        inverse = date.replace(month=date.day, day=date.month)
    except ValueError:
        return True
    return inverse.date() < fin.date() or inverse > datetime.now(timezone.utc)


async def presse(client, recherche: str, fin: datetime) -> list[tuple[datetime, str]]:
    trouves = []
    for jours in (14, 120):
        debut = fin - timedelta(days=jours)
        r = await lire(client, "https://news.google.com/rss/search",
                       q=f"{recherche} after:{debut:%Y-%m-%d} before:{fin:%Y-%m-%d}",
                       hl="en-US", gl="US", ceid="US:en")
        if r is None:
            continue
        for item in ET.fromstring(r.content).iter("item"):
            try:
                date = parsedate_to_datetime(item.findtext("pubDate"))
            except (TypeError, ValueError):
                continue
            if date_sure(date, fin):  # contrôle de chaque titre, pas seulement du filtre
                trouves.append((date, html.unescape(item.findtext("title") or "")))
        if len(trouves) >= 25:
            break
    return trouves[:45]


async def wikipedia(client, titre: str, fin: datetime) -> str:
    r = await lire(client, "https://en.wikipedia.org/w/api.php", action="query", prop="revisions",
                   titles=titre, redirects=1, rvlimit=1, rvstart=fin.strftime("%Y-%m-%dT%H:%M:%SZ"),
                   rvdir="older", rvprop="timestamp|content", rvslots="main", format="json", formatversion=2)
    try:
        rev = r.json()["query"]["pages"][0]["revisions"][0]
        date = datetime.fromisoformat(rev["timestamp"].replace("Z", "+00:00"))
        texte = rev["slots"]["main"]["content"]
    except Exception:  # noqa: BLE001
        return ""
    if date >= fin:
        return ""
    for motif in (r"<ref[^>]*/>", r"<ref.*?</ref>", r"<!--.*?-->", r"\[\[(?:File|Image):[^\n]*"):
        texte = re.sub(motif, "", texte, flags=re.S)
    texte = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", texte)
    return f"[Wikipedia: {titre}, version of {date:%Y-%m-%d}]\n{texte[:30000]}"


async def archive(client, url: str, fin: datetime) -> str:
    r = await lire(client, f"https://web.archive.org/web/{fin - timedelta(hours=1):%Y%m%d%H%M%S}id_/{url}")
    if r is None:
        return ""
    date = re.search(r"/web/(\d{14})", str(r.url))
    if not date:
        return ""
    jour = datetime.strptime(date.group(1), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    if jour >= fin or "html" not in r.headers.get("content-type", "html"):
        return ""  # la copie la plus proche peut être postérieure : refusée
    texte = re.sub(r"(?is)<(script|style|svg|nav|footer).*?</\1>", " ", r.text)
    texte = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", texte)))
    return f"[{url}, archived copy of {jour:%Y-%m-%d}]\n{texte[:12000]}" if len(texte) > 200 else ""


######################## Données chiffrées datées ########################

_yahoo, _resume_fred = donnees.yahoo, donnees.resume_fred


async def yahoo_date(client, symbole):
    s = await _yahoo(client, symbole)
    if s is None:
        return None
    limite = (quand.get() - timedelta(days=1)).date()
    n = sum(d <= limite for d in s.dates)
    if n < 60:
        return None
    return donnees.Serie(s.symbole, s.dates[:n], s.cloture[:n], s.haut[:n], s.bas[:n])


async def fred_date(client, serie, fin):
    r = await client.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": serie})
    r.raise_for_status()
    lignes = r.text.strip().splitlines()
    jours = [d for d, _ in donnees.lire_fred(r.text)]
    pas = (jours[-1] - jours[-2]).days
    # Délai de publication prudent : une donnée pas encore parue ne passe pas.
    retard = 3 if pas <= 4 else 12 if pas <= 8 else 48 if pas <= 32 else 130
    limite = (quand.get() - timedelta(days=retard)).date().isoformat()
    return _resume_fred(serie, "\n".join([lignes[0]] + [l for l in lignes[1:] if l[:10] <= limite]), fin)


async def polymarket_date(client, recherche):
    """Cotes d'alors : prix historique juste avant l'ouverture de la question."""
    t = quand.get()
    evenements = {}
    for statut in ("active", "closed"):
        r = await client.get("https://gamma-api.polymarket.com/public-search",
                             params={"q": recherche, "limit_per_type": 8, "events_status": statut,
                                     "keep_closed_markets": 1})
        if r.status_code == 200:
            evenements |= {e.get("id"): e for e in r.json().get("events") or []}
    sortie = []
    marches = [m for e in evenements.values() for m in e.get("markets") or []]
    marches.sort(key=lambda m: -float(m.get("volumeNum") or m.get("volume") or 0))
    essais = 0
    for m in marches[:200]:
        try:
            debut = datetime.fromisoformat((m.get("startDate") or m["createdAt"]).replace("Z", "+00:00"))
            fin = datetime.fromisoformat(m["endDate"].replace("Z", "+00:00"))
            ferme = str(m.get("closedTime") or "")[:19]
            if debut >= t or fin <= t or (ferme and datetime.fromisoformat(ferme).replace(tzinfo=timezone.utc) <= t):
                continue
            jeton = donnees._liste(m.get("clobTokenIds"))[0]
            issue = donnees._liste(m.get("outcomes"))[0]
        except Exception:  # noqa: BLE001
            continue
        essais += 1
        if essais > 15:
            break
        points = []
        for plage in ({"startTs": int(t.timestamp()) - 3 * 86400, "endTs": int(t.timestamp())}, {"interval": "max"}):
            h = await client.get("https://clob.polymarket.com/prices-history",
                                 params={"market": jeton, "fidelity": 720, **plage})
            if h.status_code == 200:
                points = [p for p in (h.json().get("history") or []) if p["t"] < t.timestamp()]
            if points:
                break
        if not points:
            continue
        # Pas de volume : celui d'aujourd'hui compte des échanges postérieurs.
        sortie.append({"marche": m.get("question", ""), "fin": m["endDate"][:10], "issue": issue, "prix": points[-1]["p"]})
        if len(sortie) >= donnees.MAX_MARCHES:
            break
    marques.get()["polymarket"] = sortie
    print(f"polymarket « {recherche} » : {len(evenements)} évènements, {len(marches)} marchés, {essais} essayés, {len(sortie)} gardés")
    if not sortie:
        return ""
    entete = donnees.resume_polymarket({"events": [{"markets": [{
        "question": s["marche"], "active": True, "outcomes": [s["issue"]], "outcomePrices": [s["prix"]],
        "volume": 1e6, "endDate": s["fin"]} for s in sortie]}]})
    return re.sub(r", volume \$[\d,]+", "", entete)


donnees.yahoo, donnees.fred, donnees.polymarket = yahoo_date, fred_date, polymarket_date


########################### Le bot, à la date voulue ###########################

PLAN = """You prepare archive searches for a forecaster. Today is {jour}. Answer with JSON only:
{{"news": [...], "wikipedia": [...], "pages": [...]}}
- "news": 6 short news search queries (2 to 6 words, no operators): the event itself, its latest status, expert expectations, and closely related developments.
- "wikipedia": up to 3 English Wikipedia page titles likely to hold the relevant facts, tables or base rates.
- "pages": up to 4 full URLs of official or data pages that would show the current value or status (the resolution source first).

Question: {titre}
Resolution criteria: {criteres}
"""


SEULEMENT_ARCHIVES = ("\n\nUse ONLY the archived material below, not your memory. Quote its figures exactly; "
                      "say what is missing.\n\n<material>\n")
APRES = False  # True : avec les améliorations (deuxième tour, nombre d'abord)


async def fouiller(client, plan, fin, secours=""):
    textes = lambda cle, n: [str(x) for x in (plan.get(cle) or [])][:n]  # noqa: E731
    blocs = await asyncio.gather(*[presse(client, r, fin) for r in textes("news", 6) or [secours] if r])
    titres = sorted({(d, t) for b in blocs for d, t in b}, reverse=True)
    wikis = [w for w in await asyncio.gather(*[wikipedia(client, t, fin) for t in textes("wikipedia", 3)]) if w]
    pages = [p for p in await asyncio.gather(*[archive(client, u, fin) for u in textes("pages", 4)]) if p]
    return titres, pages, wikis


def matiere_de(titres, pages, wikis) -> str:
    return ("NEWS HEADLINES (date, headline - source)\n" + "\n".join(f"{d:%Y-%m-%d} {t}" for d, t in titres)
            + "\n\n" + "\n\n".join(pages + wikis))


class OracleDate(Oracle):
    async def _run_individual_question(self, question):
        quand.set(question.open_time)
        marques.set({})
        banc._date_simulee.set(question.open_time)
        return await super()._run_individual_question(question)

    async def run_research(self, question):
        chemin = DOSSIER / "recherche" / f"{question.id_of_question}.json"
        fiche = json.loads(chemin.read_text(encoding="utf-8"))
        return fiche["rapport2"] if APRES else fiche["rapport"]


########################### Deuxième tour, sur archives ###########################

PLAN2 = """You prepare archive searches for a research assistant. Today is {jour}. Read its task below, find what the first round is missing, and answer with JSON only:
{{"news": [...], "wikipedia": [...], "pages": [...]}}
- "news": 6 short news search queries (2 to 6 words, no operators) for the missing items that matter most.
- "wikipedia": up to 3 English Wikipedia page titles. "pages": up to 4 full URLs of official or data pages.

<task>
{demande}
</task>
"""


class ChercheurArchives:
    """Prend la place du chercheur web du deuxième tour : le vrai trouverait la
    réponse. Il reçoit la vraie consigne du bot et ne lit que des archives."""

    def __init__(self, client, fin):
        self.client, self.fin, self.titres = client, fin, []

    async def invoke(self, demande):
        demande = re.sub(r"Today is \d{4}-\d\d-\d\d\.", f"Today is {self.fin:%Y-%m-%d}.", demande)
        assistant = LlmPlafonne(model=reglages.ASSISTANT, timeout=180, allowed_tries=3, max_tokens=6000)
        plan = donnees._premier_json(await assistant.invoke(PLAN2.format(jour=f"{self.fin:%Y-%m-%d}", demande=demande)))
        self.titres, pages, wikis = await fouiller(self.client, plan, self.fin)
        return await assistant.invoke(demande + SEULEMENT_ARCHIVES + matiere_de(self.titres, pages, wikis) + "\n</material>")


async def deuxieme_tour(bot, client, q) -> None:
    chemin = DOSSIER / "recherche" / f"{q.id_of_question}.json"
    fiche = json.loads(chemin.read_text(encoding="utf-8"))
    if "rapport2" in fiche:
        return
    chercheur = ChercheurArchives(client, q.open_time)
    faux = type("Faux", (OracleDate,), {"get_llm": lambda self, *a, **k: chercheur})(
        publier=False, metaculus_client=ClientLectureSeule())
    texte = await faux._deuxieme_tour(q, fiche["rapport"])
    if texte == fiche["rapport"]:
        raise RuntimeError("deuxième tour vide")
    fiche |= {"rapport2": texte, "titres2": [f"{d.isoformat()} {t}" for d, t in chercheur.titres]}
    chemin.write_text(json.dumps(fiche, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{q.id_of_question} : deuxième tour, {len(chercheur.titres)} titres, +{len(texte) - len(fiche['rapport'])} car.")


async def dossier(bot, client, q) -> None:
    chemin = DOSSIER / "recherche" / f"{q.id_of_question}.json"
    fin = q.open_time
    if chemin.exists():
        dates = [datetime.fromisoformat(t.split(" ", 1)[0]) for t in json.loads(chemin.read_text(encoding="utf-8"))["titres"]]
        if all(date_sure(d, fin) or d.date() == fin.date() for d in dates):
            return
    quand.set(fin), marques.set({}), banc._date_simulee.set(fin)
    assistant = LlmPlafonne(model=reglages.ASSISTANT, timeout=180, allowed_tries=3, max_tokens=6000)
    plan = donnees._premier_json(await assistant.invoke(PLAN.format(
        jour=f"{fin:%Y-%m-%d}", titre=q.question_text, criteres=q.resolution_criteria)))
    titres, pages, wikis = await fouiller(client, plan, fin, q.question_text)
    # TOUJOURS la ligne « Today is » de l'époque dans les consignes du bot.
    chiffres = ""
    try:
        chiffres = await asyncio.wait_for(donnees.rassembler(q, assistant), 90)
    except Exception as e:  # noqa: BLE001
        print(f"données {q.id_of_question} : {type(e).__name__}")
    matiere = matiere_de(titres, pages, wikis)
    consignes = {
        "Latest news and current status": "Find the most recent and relevant news, and the current status of "
        "everything the resolution criteria depend on. Give dates and sources. Say clearly if the event already "
        "happened or the figure is already known.",
        "Base rates, trends and expectations": "Find how often comparable events happened in the past, the "
        "historical data or trend for the quantity involved, scheduled dates that matter before the deadline, and "
        "what domain experts or financial markets expect. Give numbers, dates and sources.",
    }
    async def rapport(consigne):
        demande = re.sub(r"Today is \d{4}-\d\d-\d\d\.", f"Today is {fin:%Y-%m-%d}.", bot._consigne_recherche(q, consigne))
        return await assistant.invoke(
            demande + SEULEMENT_ARCHIVES + matiere + "\n</material>")
    parties = await asyncio.gather(*[rapport(c) for c in consignes.values()])
    morceaux = [f"## {t}\n{p}" for t, p in zip(consignes, parties)] + ([chiffres] if chiffres else [])
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps({
        "question": q.question_text, "ouverture": fin.isoformat(), "plan": plan,
        "titres": [f"{d.isoformat()} {t}" for d, t in titres],
        "pages": [p.split("\n", 1)[0] for p in pages + wikis], "marches": marques.get().get("polymarket", []),
        "rapport": "\n\n".join(morceaux)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{q.id_of_question} : {len(titres)} titres, {len(pages)} pages, {len(wikis)} wiki, "
          f"{len(marques.get().get('polymarket', []))} marchés, données {len(chiffres)} car.")


async def chercher(qs):
    bot = OracleDate(publier=False, metaculus_client=ClientLectureSeule())
    async with httpx.AsyncClient(timeout=40, headers=UA, follow_redirects=True) as client:
        limite = asyncio.Semaphore(8)

        async def une(q):
            async with limite:
                await dossier(bot, client, q)
                if isinstance(q, BinaryQuestion):
                    await deuxieme_tour(bot, client, q)
        for q, r in zip(qs, await asyncio.gather(*[une(q) for q in qs], return_exceptions=True)):
            if isinstance(r, BaseException):
                print(f"ÉCHEC recherche {q.id_of_question} : {type(r).__name__} {str(r)[:200]}")


async def estimer(qs, plafond):
    bot = OracleDate(publier=False, metaculus_client=ClientLectureSeule())
    chemin = DOSSIER / ("previsions-apres.jsonl" if APRES else "previsions.jsonl")
    if APRES:
        qs = [q for q in qs if isinstance(q, BinaryQuestion)]
    faites = {json.loads(l)["id"] for l in chemin.read_text(encoding="utf-8").splitlines()} if chemin.exists() else set()
    qs = [q for q in qs if q.id_of_question not in faites and (DOSSIER / "recherche" / f"{q.id_of_question}.json").exists()]
    for i in range(0, len(qs), 5):
        if depense() + 0.13 * len(qs[i:i + 5]) > plafond:
            print(f"Plafond proche ({depense():.2f} $) : arrêt, {len(qs) - i} questions non faites.")
            break
        lot = qs[i:i + 5]
        rapports = await bot.forecast_questions(lot, return_exceptions=True)
        with chemin.open("a", encoding="utf-8") as f:
            for q, r in zip(lot, rapports):
                fiche = journal.CARNET.fiches.get(journal.cle(q), journal.Fiche())
                if not isinstance(r, ForecastReport):
                    print(f"ÉCHEC {q.id_of_question} : {str(r)[:300]}")
                    continue
                f.write(json.dumps({
                    "id": q.id_of_question, "type": type(q).__name__, "estimations": fiche.estimations,
                    "finale": journal.courbe_finale(r.prediction), "couts": fiche.couts,
                    "erreurs": r.errors, "explication": r.explanation}, ensure_ascii=False, default=str) + "\n")
        print(f"{i + len(lot)} questions, {depense():.2f} $")


def depense() -> float:
    return sum(l[4] for l in compteurs.PAR_MODELE.lignes.values())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["chercher", "estimer"])
    a.add_argument("--plafond", type=float, required=True)
    a.add_argument("--nombre", type=int, default=999)
    a.add_argument("--apres", action="store_true", help="avec les améliorations, oui/non seulement")
    a.add_argument("--oui-non", action="store_true")
    a.add_argument("--sauf", type=int, nargs="*", default=[])
    a = a.parse_args()
    choix = [q for q in questions() if q.id_of_question not in a.sauf
             and (isinstance(q, BinaryQuestion) or not a.oui_non)][:a.nombre]
    APRES = reglages.NOMBRE_D_ABORD = a.apres
    reglages.DELAI_DEUXIEME_TOUR = 1200  # les archives répondent lentement
    reglages.DEUXIEME_TOUR = True  # ici, seulement sur archives (étape « chercher »)
    logging.basicConfig(level=logging.WARNING)
    budget = lire_le_budget()
    print(budget.en_clair())
    if budget.reste_total < 10:
        sys.exit("Budget du bot trop bas : le banc ne dépense rien.")
    avant = dict(budget.directs)
    compteurs.COMPTEUR_DIRECT.depense = dict(budget.directs)
    try:
        # Ce compteur-là compte chaque appel deux fois ; depense() suit le vrai coût.
        with MonetaryCostManager(2 * a.plafond):
            asyncio.run(chercher(choix) if a.etape == "chercher" else estimer(choix, a.plafond))
    finally:
        print("\n".join(compteurs.PAR_MODELE.en_clair()))
        print(lire_le_budget().en_clair())
        print(f"TOTAL de ce lancement : {depense():.3f} $")
        with (DOSSIER / "depenses.jsonl").open("a") as f:
            f.write(json.dumps({"etape": a.etape, "total": depense(), "directs": {
                k: round(v - avant.get(k, 0), 6) for k, v in compteurs.COMPTEUR_DIRECT.depense.items()}}) + "\n")
