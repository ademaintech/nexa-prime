"""Données chiffrées : plan, calculs et assemblage, sans réseau."""

import asyncio
import math
from datetime import datetime, timedelta, timezone

import httpx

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
            '"fred_series": ["UNRATE"], "market_search": "Nvidia 200"}'
    assert donnees.lire_le_plan(texte) == (["NVDA", "^GSPC", "A"], ["UNRATE"], "Nvidia 200")
    assert donnees.lire_le_plan("no json") == ([], [], "")
    assert donnees.lire_le_plan('{"symbols": "NVDA"}') == ([], [], "")


def test_fourchette_des_cours_suit_la_volatilite():
    debut = datetime(2026, 1, 1, tzinfo=timezone.utc)
    dates = [debut + timedelta(days=i) for i in range(250)]
    cours = [100 * math.exp(0.01 * (1 if i % 2 else -1)) for i in range(250)]
    texte = donnees.resume_des_cours("NVDA", dates, cours, jours=30)
    assert "Daily volatility: 2.00%" in texte
    assert "p50 " in texte and "p95 " in texte
    assert donnees.resume_des_cours("NVDA", dates[:10], cours[:10], 30) == ""


def test_fred_et_polymarket():
    csv = "DATE,UNRATE\n" + "\n".join(f"2025-{m:02d}-01,{4 + m / 10}" for m in range(1, 13))
    assert "2025-12-01 5.2" in donnees.resume_fred("UNRATE", csv)
    marches = {"events": [{"markets": [
        {"question": "Nvidia above 200?", "outcomes": '["Yes","No"]',
         "outcomePrices": '["0.31","0.69"]', "volumeNum": 50000, "endDate": "2027-01-05T00:00:00Z"},
        {"question": "Closed one", "closed": True, "outcomes": '["Yes","No"]',
         "outcomePrices": '["1","0"]'},
    ]}]}
    texte = donnees.resume_polymarket(marches)
    assert "Yes 31%" in texte and "Closed one" not in texte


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
            plan = '{"symbols": ["NVDA"], "fred_series": ["X"], "market_search": "nvidia"}'
            avec = await donnees.rassembler(question(), Assistant(plan), client)
            sans = await donnees.rassembler(question(), Assistant("rien"), client)
            return avec, sans

    avec, sans = asyncio.run(lancer())
    assert avec.startswith("## Hard data") and "FRED X" in avec and "NVDA" not in avec
    assert sans == ""
