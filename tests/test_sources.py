"""Recherche de GPT et lecture des pages citées, sans réseau ni dépense."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from litellm import ResponsesAPIResponse

import budget
import journal
import oracle
import pages
import reglages
from tests.test_oracle import monde, prevoir, question_binaire  # noqa: F401

GPT_WEB = reglages.NOM_RECHERCHE_GPT


def consignes(monde, modeles):
    return [c for m, c in monde.appels if m in modeles]


# ------------------------------------------------------------ recherche GPT


def test_gpt_cherche_une_fois_pour_toutes_les_estimations(monde):
    prevoir(question_binaire())
    recherches = consignes(monde, [GPT_WEB])
    assert len(recherches) == 1 and "Resolves Yes\nif it rains." in recherches[0]
    estimations = consignes(monde, reglages.PREVISIONNISTES)
    assert len(estimations) == 6 and all("GPT facts." in c for c in estimations)


def test_gpt_en_panne_ne_bloque_pas(monde):
    monde.pannes.add(GPT_WEB)
    assert prevoir(question_binaire()).prediction > 0
    estimations = consignes(monde, reglages.PREVISIONNISTES)
    assert all("Some news" in c and "(OpenAI)" not in c for c in estimations)


def test_gpt_seul_ne_suffit_pas(monde):
    monde.pannes.add(reglages.CHERCHEUR)
    with pytest.raises(Exception, match="recherches web"):
        prevoir(question_binaire())


def test_gpt_se_coupe(monde, monkeypatch):
    monkeypatch.setattr(reglages, "CHERCHEUR_GPT", None)
    assert prevoir(question_binaire()).prediction > 0
    assert consignes(monde, [GPT_WEB]) == []


def reponse_openai():
    def message(numero, texte):
        return {
            "type": "message", "id": f"m{numero}", "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": texte, "annotations": []}],
        }

    def recherche(numero, action):
        return {
            "type": "web_search_call", "id": f"w{numero}", "status": "completed",
            "action": action,
        }

    return ResponsesAPIResponse(
        id="r", created_at=0, object="response", model="gpt-6.2-sol",
        status="completed", error=None, incomplete_details=None, instructions=None,
        metadata=None, parallel_tool_calls=True, temperature=None, tool_choice="auto",
        tools=[], top_p=None,
        output=[
            recherche(1, {"type": "search", "query": "a"}),
            message(1, "Je cherche."),
            recherche(2, {"type": "search", "query": "b"}),
            recherche(3, {"type": "open_page", "url": "https://a.org"}),
            message(2, "Voici les faits."),
        ],
        usage={"input_tokens": 10_000, "output_tokens": 1_000, "total_tokens": 11_000},
    )


def test_cout_et_texte_de_la_recherche_gpt(monkeypatch, tmp_path):
    """Vraie forme de réponse d'OpenAI : tout le texte, recherches comptées à part."""
    monkeypatch.setenv("ORACLE_COMPTEUR", str(tmp_path / "depenses.json"))
    monkeypatch.setattr(budget, "COMPTEUR_DIRECT", budget.CompteurDirect())
    monkeypatch.setattr(budget, "PAR_MODELE", budget.ParModele())
    monkeypatch.setattr(journal, "CARNET", journal.Carnet())
    recus = {}

    async def faux_aresponses(**kwargs):
        recus.update(kwargs)
        return reponse_openai()

    monkeypatch.setattr(
        "forecasting_tools.ai_models.general_llm.aresponses", faux_aresponses
    )
    llm = oracle.Oracle().get_llm("recherche_gpt", "llm")
    texte = asyncio.run(llm.invoke("Cherche."))
    assert "Voici les faits." in texte
    assert recus["tools"][0]["type"] == "web_search" and recus["max_tool_calls"] == 3
    # 10 000 lus x 2 $/M + 1 000 écrits x 10 $/M + 3 actions web x 0,01 $
    attendu = 0.02 + 0.01 + 0.03
    assert budget.COMPTEUR_DIRECT.depense["openai"] == pytest.approx(attendu)
    assert budget.PAR_MODELE.lignes[GPT_WEB][3] == 3


# ------------------------------------------------------------- pages citées


def question(**champs):
    base = dict(
        question_text="CPI?", resolution_criteria="", fine_print="", background_info=""
    )
    return SimpleNamespace(**{**base, **champs})


def test_adresses_citees():
    q = question(
        resolution_criteria=(
            "Per [BLS](https://www.bls.gov/cpi/). See https://a.org/x_(y), "
            "https://www.metaculus.com/questions/1 and https://x.com/a."
        ),
        fine_print="https://www.bls.gov/cpi/ or http://127.0.0.1/a http://169.254.169.254/ "
        "http://localhost/ http://127.1/",
        background_info="https://b.org/1#haut https://c.org/2",
    )
    assert pages.adresses(q) == [
        "https://www.bls.gov/cpi/", "https://a.org/x_(y)", "https://b.org/1"
    ]


def test_sans_cotes_les_marches_ne_sont_pas_lus(monkeypatch):
    q = question(resolution_criteria="https://polymarket.com/event/a")
    assert pages.adresses(q)
    monkeypatch.setattr(reglages, "COTES_DES_MARCHES", False)
    assert pages.adresses(q) == []


def test_html_en_texte():
    html = (
        "<html><head><title>CPI</title><script>var a=1</script></head><body>"
        "<nav>Menu</nav><table><tr><td>Nov</td><td>3.1&nbsp;%</td></tr></table>"
        "<p>Next: Jan 13</p></body></html>"
    )
    assert pages.en_texte(html) == "CPI\n| Nov | 3.1 %\nNext: Jan 13"


class FauxAssistant:
    def __init__(self, reponse="- CPI Nov: 3.1%"):
        self.reponse, self.consignes = reponse, []

    async def invoke(self, consigne):
        self.consignes.append(consigne)
        return self.reponse


def lire(q, assistant, serveur):
    async def lancer():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(serveur), follow_redirects=True,
            event_hooks={"request": [pages._verifier_l_hote]},
        ) as client:
            return await pages.rassembler(q, assistant, client)

    return asyncio.run(lancer())


PAGE = "<html><body><p>" + "CPI rose 3.1% in November. " * 10 + "</p></body></html>"


def test_page_lue_et_relevee():
    assistant = FauxAssistant()
    texte = lire(
        question(resolution_criteria="https://a.org/cpi"), assistant,
        lambda r: httpx.Response(200, html=PAGE),
    )
    assert "https://a.org/cpi" in texte and "3.1%" in texte
    assert "CPI rose 3.1%" in assistant.consignes[0]


def test_page_en_echec_ou_inutile_ignoree():
    def serveur(requete):
        if requete.url.host == "pdf.org":
            return httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"})
        return httpx.Response(403)

    q = question(resolution_criteria="https://a.org/ https://pdf.org/b")
    assistant = FauxAssistant()
    assert lire(q, assistant, serveur) == "" and assistant.consignes == []
    q = question(resolution_criteria="https://a.org/")
    vide = lire(q, FauxAssistant("NOTHING."), lambda r: httpx.Response(200, html=PAGE))
    assert vide == ""


def test_redirection_vers_le_reseau_local_refusee():
    vues = []

    def serveur(requete):
        vues.append(requete.url.host)
        return httpx.Response(302, headers={"location": "http://169.254.169.254/"})

    q = question(resolution_criteria="https://a.org/")
    assert lire(q, FauxAssistant(), serveur) == "" and vues == ["a.org"]


def test_page_transmise_a_chaque_estimation(monde, monkeypatch):
    async def faux_lire(client, adresse):
        return "CPI rose 3.1% in November. " * 10

    monkeypatch.setattr(pages, "lire", faux_lire)
    q = question_binaire()
    q.resolution_criteria = "Source: https://a.org/cpi"
    prevoir(q)
    estimations = consignes(monde, reglages.PREVISIONNISTES)
    assert len(estimations) == 6
    assert all("Pages cited in the question" in c for c in estimations)
