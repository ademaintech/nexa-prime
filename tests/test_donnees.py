"""Données chiffrées : plan, calendrier, calculs directs et assemblage, sans réseau."""

import asyncio
import math
import random
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

import donnees
from forecasting_tools import BinaryQuestion


def question(jours=10):
    return BinaryQuestion(
        question_text="Will Nvidia close above $200 on 2027-01-05?",
        id_of_post=1, id_of_question=1,
        page_url="https://www.metaculus.com/questions/1/",
        resolution_criteria="Per Yahoo Finance close.",
        scheduled_resolution_time=datetime.now(timezone.utc) + timedelta(days=jours),
    )


def test_plan_lu_et_nettoye():
    texte = 'Sure: {"symbols": ["NVDA", "rm -rf /", "^GSPC", "A", "B"], ' \
            '"pairs": [["NVDA", "MSFT"], ["x y", "Z"]], "fred_series": ["UNRATE"], ' \
            '"start_date": "2026-12-18", "target_date": "2027-01-04", "market_search": "Nvidia 200"}'
    plan = donnees.lire_le_plan(texte)
    assert plan.symboles == ["NVDA", "^GSPC", "A"] and plan.paires == [("NVDA", "MSFT")]
    assert plan.series == ["UNRATE"] and plan.recherche == "Nvidia 200"
    assert plan.debut == date(2026, 12, 18) and plan.fin == date(2027, 1, 4)
    vide = donnees.lire_le_plan("no json")
    assert (vide.symboles, vide.series, vide.recherche, vide.fin) == ([], [], "", None)
    assert donnees.lire_le_plan('{"symbols": "NVDA", "target_date": "bientôt"}').fin is None


def test_calendrier_des_seances_fin_decembre():
    # Du 21/12/2026 au 01/01/2027 : 10 jours ouvrés, mais 8 séances (25/12 et 01/01).
    assert donnees.seances_entre(date(2026, 12, 18), date(2027, 1, 1)) == 8
    assert donnees.seances_entre(date(2026, 12, 18), date(2027, 1, 1), crypto=True) == 14


def test_ecart_type_fred_sur_serie_courte():
    # 100, 102, 101 : variations +2 et -1, écart-type 1,5 (et non 0).
    assert donnees.ecarts_successifs([100, 102, 101]) == [2, -1]
    for n in (3, 24, 25, 26):
        assert len(donnees.ecarts_successifs(list(range(n)))) == min(n - 1, 24)
    csv = "DATE,X\n2026-01-01,100\n2026-02-01,102\n2026-03-01,101\n2026-04-01,.\n"
    assert "1.5" in donnees.resume_fred("X", csv)


def serie(symbole, n=500, vol=0.02, graine=1, haut=1.01):
    hasard = random.Random(graine)
    debut = date(2025, 1, 1)
    dates, cours, x = [], [], 100.0
    jour = debut
    while len(dates) < n:
        jour += timedelta(days=1)
        if jour.weekday() < 5:
            x *= math.exp(hasard.gauss(0, vol))
            dates.append(jour)
            cours.append(x)
    return donnees.Serie(symbole, dates, cours, [c * haut for c in cours], [c / haut for c in cours])


def test_calcul_direct_des_cours():
    s = serie("NVDA")
    fin = s.dates[-1] + timedelta(days=14)
    texte = donnees.resume_des_cours(s, fin)
    assert "10 trading sessions left" in texte
    assert "Close on" in texte and "Highest intraday high of the coming sessions" in texte
    # Médiane proche du dernier cours (pas de tendance), p95 au-dessus, p5 en dessous.
    ligne = next(l for l in texte.splitlines() if l.startswith("- Close"))
    valeurs = [float(v.split()[1].replace(",", "")) for v in ligne.split(": ")[1].split(", ")]
    assert valeurs[0] < s.cloture[-1] < valeurs[-1]
    assert abs(valeurs[3] / s.cloture[-1] - 1) < 0.03
    assert donnees.resume_des_cours(s, None).count("\n") == 1


def test_ecart_de_rendement_apparie():
    a = serie("NVDA", graine=1)
    b = serie("MSFT", graine=1)  # mêmes mouvements : l'écart reste quasi nul
    fin = a.dates[-1] + timedelta(days=21)
    texte = donnees.resume_paire(a, b, fin, None)
    assert "Return of NVDA minus return of MSFT" in texte and "p95 0 pp" in texte
    c = serie("MSFT", graine=2)
    debut = a.dates[-5]
    texte = donnees.resume_paire(a, c, fin, debut)
    assert "Already realised" in texte and " pp" in texte


def test_fred_calcul_direct():
    debut = date(2020, 1, 1)
    lignes = ["DATE,DGS10"]
    jour, v = debut, 4.0
    hasard = random.Random(3)
    while jour < date(2026, 12, 17):
        jour += timedelta(days=1)
        if jour.weekday() < 5:
            v += hasard.gauss(0, 0.05)
            lignes.append(f"{jour},{v:.2f}")
    texte = donnees.resume_fred("DGS10", "\n".join(lignes), date(2026, 12, 31))
    assert "Direct calculation for 2026-12-31" in texte


class Assistant:
    def __init__(self, texte):
        self.texte = texte

    async def invoke(self, consigne):
        return self.texte


def test_rassembler_ne_fait_jamais_echouer():
    def repondre(requete):
        if "yahoo" in requete.url.host:
            return httpx.Response(500)
        if "fred" in requete.url.host:
            return httpx.Response(200, text="DATE,X\n2026-01-01,1\n2026-02-01,2\n2026-03-01,3\n")
        return httpx.Response(200, json={"events": []})

    async def lancer():
        async with httpx.AsyncClient(transport=httpx.MockTransport(repondre)) as client:
            plan = '{"symbols": ["NVDA"], "pairs": [["NVDA", "MSFT"]], "fred_series": ["X"], "market_search": "nvidia"}'
            avec = await donnees.rassembler(question(), Assistant(plan), client)
            sans = await donnees.rassembler(question(), Assistant("rien"), client)
            return avec, sans

    avec, sans = asyncio.run(lancer())
    assert avec.startswith("## Hard data") and "FRED X" in avec and "NVDA" not in avec
    assert sans == ""


def test_polymarket():
    marches = {"events": [{"markets": [
        {"question": "Nvidia above 200?", "outcomes": '["Yes","No"]',
         "outcomePrices": '["0.31","0.69"]', "volumeNum": 50000, "endDate": "2027-01-05T00:00:00Z"},
        {"question": "Closed one", "closed": True, "outcomes": '["Yes","No"]',
         "outcomePrices": '["1","0"]'},
    ]}]}
    texte = donnees.resume_polymarket(marches)
    assert "Yes 31%" in texte and "Closed one" not in texte
