"""
Tests sans réseau : de faux modèles répondent, un faux Metaculus enregistre
ce qu'on lui envoie. Aucune clé nécessaire, aucune dépense.
"""

import asyncio
import inspect
import json
import re
from datetime import datetime, timedelta, timezone

import litellm
import pytest
import requests
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    GeneralLlm,
    MetaculusClient,
    MultipleChoiceQuestion,
    NumericQuestion,
)

import budget
import journal
import main
import oracle
import reglages

CLAUDE, GPT, GEMINI = reglages.PREVISIONNISTES
DEMAIN = datetime.now(timezone.utc) + timedelta(days=1)


def question_binaire(numero=1, **champs):
    return BinaryQuestion(
        question_text=f"Will it rain? ({numero})",
        resolution_criteria="Resolves Yes\nif it rains.",
        fine_print="None",
        id_of_post=numero,
        id_of_question=1000 + numero,
        page_url=f"https://www.metaculus.com/questions/{numero}",
        **{"close_time": DEMAIN, **champs},
    )


def question_choix():
    return MultipleChoiceQuestion(
        question_text="Who wins?",
        options=["Blue", "Red"],
        id_of_post=2,
        id_of_question=1002,
        page_url="https://www.metaculus.com/questions/2",
    )


def question_nombre():
    return NumericQuestion(
        question_text="How many?",
        lower_bound=0,
        upper_bound=100,
        open_lower_bound=False,
        open_upper_bound=True,
        id_of_post=3,
        id_of_question=1003,
        page_url="https://www.metaculus.com/questions/3",
    )


def question_date():
    return DateQuestion(
        question_text="When?",
        lower_bound=datetime(2027, 1, 1, tzinfo=timezone.utc),
        upper_bound=datetime(2028, 1, 1, tzinfo=timezone.utc),
        open_lower_bound=False,
        open_upper_bound=True,
        id_of_post=4,
        id_of_question=1004,
        page_url="https://www.metaculus.com/questions/4",
    )


class FauxMonde:
    """Remplace les modèles d'IA et l'API de Metaculus."""

    def __init__(self):
        self.appels = []  # (modèle, consigne)
        self.envois = []  # (adresse, contenu)
        self.pannes = set()  # modèles en panne
        self.probabilites = {CLAUDE: 20, GPT: 30, GEMINI: 70}
        self.mauvaises_options = set()
        # Ce que répond le compteur d'OpenRouter.
        self.compteur = {"usage": 1.5, "limit_remaining": 38.5}
        self.statut_compteur = 200

    async def repondre(self, llm, consigne):
        # La recherche de GPT et ses estimations passent par le même modèle.
        nom = getattr(llm, "nom_au_bilan", None) or llm.model
        self.appels.append((nom, consigne))
        if nom in self.pannes:
            raise RuntimeError("panne simulée")
        return await litellm.acompletion(
            model=llm.model,
            messages=[{"role": "user", "content": consigne}],
            mock_response=self._texte(nom, consigne),
        )

    def _texte(self, modele, consigne):
        if modele == reglages.CHERCHEUR:
            return "Some news, 2026-12-01."
        if modele == reglages.CHERCHEUR_PERPLEXITY:
            return "Perplexity facts."
        if modele == reglages.NOM_RECHERCHE_GPT:
            return "GPT facts."
        if "convert text into structured data" in consigne:
            texte = re.search(r"START TEXT(.*)END TEXT", consigne, re.S).group(1)
            return texte[texte.index("JSON:") + 5 : texte.rindex("<><>")].strip(" <>\n")
        if modele == reglages.ASSISTANT:
            return "A summary."
        if "Percentile 10: YYYY" in consigne:
            valeurs = [
                {"percentile": p, "value": f"2027-0{m}-01T00:00:00Z"}
                for p, m in zip((0.1, 0.2, 0.4, 0.6, 0.8, 0.9), (2, 3, 4, 5, 6, 7))
            ]
            return "JSON:" + json.dumps(valeurs)
        if "Percentile 10: XX" in consigne:
            decalage = {CLAUDE: 0, GPT: 5, GEMINI: 10}.get(modele, 2)
            valeurs = [
                {"percentile": p, "value": v + decalage}
                for p, v in zip((0.1, 0.2, 0.4, 0.6, 0.8, 0.9), (10, 20, 30, 40, 50, 60))
            ]
            return "JSON:" + json.dumps(valeurs)
        p = self.probabilites[modele] / 100
        if "Option_A" in consigne:
            noms = ["Blue", "Green" if modele in self.mauvaises_options else "Red"]
            options = [
                {"option_name": nom, "probability": x}
                for nom, x in zip(noms, (p, round(1 - p, 2)))
            ]
            return "JSON:" + json.dumps({"predicted_options": options})
        return "JSON:" + json.dumps({"prediction_in_decimal": p})

    def obtenir(self, adresse, headers=None, **_):
        assert adresse == budget.ADRESSE, "lecture réseau inattendue"
        assert headers == {"Authorization": "Bearer faux"}
        reponse = requests.Response()
        reponse.status_code = self.statut_compteur
        reponse._content = json.dumps({"data": self.compteur}).encode()
        return reponse

    def poster(self, adresse, json=None, **_):
        self.envois.append((adresse, json))
        reponse = requests.Response()
        reponse.status_code = 201
        reponse._content = b"{}"
        return reponse


@pytest.fixture
def monde(monkeypatch, tmp_path):
    faux = FauxMonde()

    async def faux_appel(self, consigne):
        return await faux.repondre(self, consigne)

    monkeypatch.setattr(GeneralLlm, "_call_litellm", faux_appel)
    monkeypatch.setattr(requests, "post", faux.poster)
    monkeypatch.setattr(requests, "get", faux.obtenir)
    monkeypatch.setattr(MetaculusClient, "_sleep_between_requests", lambda self: None)
    monkeypatch.setenv("METACULUS_TOKEN", "faux")
    monkeypatch.setenv("OPENROUTER_API_KEY", "faux")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "faux")
    monkeypatch.setenv("OPENAI_API_KEY", "faux")
    monkeypatch.setenv("ORACLE_COMPTEUR", str(tmp_path / "compteur" / "depenses.json"))
    monkeypatch.setenv("ORACLE_COMPTEUR_NOUVEAU", "oui")
    monkeypatch.setenv("ORACLE_JOURNAL", str(tmp_path / "compteur" / "journal.csv"))
    monkeypatch.setenv("ORACLE_ATTENTE", str(tmp_path / "attente" / "attente.csv"))
    for nom in ("ORACLE_ACTIF", "ORACLE_TOURNOIS", "GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT"):
        monkeypatch.delenv(nom, raising=False)
    # Remis à sa valeur après chaque test : le mode économique le coupe.
    monkeypatch.setattr(reglages, "DEUXIEME_TOUR", reglages.DEUXIEME_TOUR)
    monkeypatch.chdir(tmp_path)
    return faux


def servir(monkeypatch, par_tournoi):
    demandes = []

    def lire(self, tournoi, *_, **__):
        demandes.append(tournoi)
        resultat = par_tournoi.get(tournoi, [])
        if isinstance(resultat, Exception):
            raise resultat
        return resultat

    monkeypatch.setattr(
        MetaculusClient, "get_all_open_questions_from_tournament", lire
    )
    return demandes


def prevoir(question, **options):
    return asyncio.run(oracle.Oracle(**options).forecast_question(question))


# ---------------------------------------------------------------- prévisions


def cotes_moyennes(*probas):
    """Moyenne géométrique des cotes : la combinaison des prévisions binaires."""
    import math
    m = sum(math.log(p / (1 - p)) for p in probas) / len(probas)
    return 1 / (1 + math.exp(-m))


COMBINE = cotes_moyennes(0.2, 0.2, 0.3, 0.3, 0.3, 0.7)  # 32,2 %


def test_six_estimations_gpt_trois_claude_deux_gemini_une(monde):
    rapport = prevoir(question_binaire())
    estimations = [
        modele
        for modele, consigne in monde.appels
        if modele in reglages.PREVISIONNISTES
    ]
    assert sorted(estimations) == sorted([CLAUDE] * 2 + [GPT] * 3 + [GEMINI])
    assert rapport.prediction == pytest.approx(COMBINE)


def test_bornes_binaires_2_98(monde):
    for m in monde.probabilites:
        monde.probabilites[m] = 99
    assert prevoir(question_binaire()).prediction == pytest.approx(0.98)


def test_gpt_raisonne_davantage():
    llm = oracle.Oracle()._llms["forecaster_2"]
    assert llm.model == GPT and llm.litellm_kwargs["reasoning_effort"] == "high"


def test_deux_recherches_transmises_a_chaque_modele(monde):
    prevoir(question_binaire())
    recherches = [c for m, c in monde.appels if m == reglages.CHERCHEUR]
    # Le deuxième tour est coupé par défaut (tests/test_deux_tours.py l'allume).
    assert len(recherches) == 2 and len(set(recherches)) == 2
    assert all("Resolves Yes\nif it rains." in c for c in recherches)
    for modele, consigne in monde.appels:
        if modele in reglages.PREVISIONNISTES:
            assert "Latest news" in consigne and "Base rates" in consigne


def test_recherche_web_limitee_et_reservee_au_chercheur(monde):
    """En direct, au plus 5 recherches web par consigne ; par OpenRouter, la
    recherche du fabricant. Les autres modèles ne vont pas sur le web."""
    chercheur = oracle.Oracle().get_llm("researcher", "llm")
    if reglages.CLAUDE_EN_DIRECT:
        assert reglages.CHERCHEUR.startswith("anthropic/")
        assert chercheur.litellm_kwargs["web_search_options"] == {
            "search_context_size": "medium"
        }
    else:
        assert reglages.CHERCHEUR == "openrouter/anthropic/claude-haiku-5.5:online"
        assert chercheur.litellm_kwargs["extra_body"] == {
            "plugins": [{"id": "web", "engine": "native"}]
        }
    for role in ("forecaster_1", "forecaster_2", "forecaster_3", "summarizer", "parser"):
        llm = oracle.Oracle().get_llm(role, "llm")
        assert "web_search_options" not in llm.litellm_kwargs
        assert "extra_body" not in llm.litellm_kwargs
        assert not llm.model.endswith(":online")


def test_gpt_en_direct_gemini_par_openrouter():
    claude = "anthropic" if reglages.CLAUDE_EN_DIRECT else "openrouter"
    assert [budget.fournisseur(m) for m in reglages.PREVISIONNISTES] == [
        claude, "openai", "openrouter"
    ]
    attendus = {"openai", "openrouter"} | ({"anthropic"} if reglages.CLAUDE_EN_DIRECT else set())
    assert budget.fournisseurs_utilises() == attendus


def test_tous_les_types_de_questions(monde):
    choix = prevoir(question_choix()).prediction.to_dict()
    assert choix["Blue"] == pytest.approx(1 / 3, abs=0.01)
    nombre = prevoir(question_nombre()).prediction.get_cdf()
    assert len(nombre) == 201
    assert len(prevoir(question_date()).prediction.get_cdf()) == 201


def test_borne_ouverte_peut_etre_depassee(monde):
    prevoir(question_date())  # borne haute ouverte
    consignes = [c for m, c in monde.appels if m in reglages.PREVISIONNISTES]
    assert consignes and all("upper bound is open" in c for c in consignes)
    monde.appels.clear()
    prevoir(question_nombre())  # borne basse fermée, haute ouverte
    consignes = [c for m, c in monde.appels if m in reglages.PREVISIONNISTES]
    assert all("lower bound is open" not in c for c in consignes)


def test_un_modele_en_panne_ne_bloque_pas(monde):
    monde.pannes.add(GEMINI)
    rapport = prevoir(question_binaire())
    assert rapport.prediction == pytest.approx(cotes_moyennes(0.2, 0.2, 0.3, 0.3, 0.3))
    assert len(rapport.errors) == 1


def test_deux_modeles_en_panne_pas_de_prevision(monde):
    monde.pannes |= {GPT, GEMINI}
    with pytest.raises(Exception, match="successful predictions"):
        prevoir(question_binaire(), publier=True)
    assert monde.envois == []


def test_recherche_en_panne_pas_de_prevision_a_l_aveugle(monde):
    monde.pannes.add(reglages.CHERCHEUR)
    with pytest.raises(Exception, match="recherches web"):
        prevoir(question_binaire(), publier=True)
    assert monde.envois == []


def test_options_inventees_ecartees(monde):
    monde.mauvaises_options.add(GEMINI)
    rapport = prevoir(question_choix())
    assert rapport.prediction.to_dict()["Blue"] == pytest.approx(0.26, abs=0.01)


def test_le_cout_est_estime(monde):
    assert prevoir(question_binaire()).price_estimate > 0


def test_chaque_modele_a_un_prix():
    modeles = {
        *reglages.PREVISIONNISTES,
        reglages.CHERCHEUR,
        reglages.CHERCHEUR_PERPLEXITY,
        reglages.ASSISTANT,
    }
    assert modeles <= set(reglages.PRIX)


# ---------------------------------------------------------------- publication


def test_essai_ne_publie_rien(monde, monkeypatch):
    demandes = servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    assert main.lancer("essai") == 0
    assert demandes == [reglages.ZONE_ENTRAINEMENT]
    assert monde.envois == []
    assert (main.DOSSIER_RAPPORTS / "question-1.md").exists()


def test_verrou_sur_toutes_les_fonctions_qui_ecrivent(monde):
    """Échouera si une mise à jour de la bibliothèque ajoute une écriture."""
    client = oracle.ClientLectureSeule()
    ecritures = re.compile(r"requests\.(post|put|patch|delete)\(")
    lecture_par_post = {"_get_acting_user_forecasts"}
    noms = [
        nom
        for nom, fonction in inspect.getmembers(MetaculusClient, callable)
        if not nom.startswith("__")
        and nom not in lecture_par_post
        and ecritures.search(inspect.getsource(fonction))
    ]
    assert "_post_question_prediction" in noms and "post_question_comment" in noms
    for nom in noms:
        with pytest.raises(oracle.PublicationInterdite):
            getattr(client, nom)()
    assert monde.envois == []


@pytest.mark.parametrize("valeur", [None, "", "non", "true"])
def test_tournoi_en_pause_par_defaut(monde, monkeypatch, valeur):
    if valeur is not None:
        monkeypatch.setenv("ORACLE_ACTIF", valeur)
    demandes = servir(monkeypatch, {})
    assert main.lancer("tournoi") == 0
    assert demandes == [] and monde.appels == [] and monde.envois == []


def test_tournoi_actif_publie_prevision_et_commentaire(monde, monkeypatch, capsys):
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    monkeypatch.setenv("ORACLE_TOURNOIS", "123, minibench")
    deja_faite = question_binaire(9, already_forecasted=True)
    demandes = servir(
        monkeypatch, {123: [question_binaire(), deja_faite], "minibench": []}
    )
    assert main.lancer("tournoi") == 0
    assert demandes == [123, "minibench"]
    (adresse_1, prevision), (adresse_2, commentaire) = monde.envois
    assert adresse_1.endswith("/questions/forecast/")
    assert prevision[0]["question"] == 1001
    assert prevision[0]["probability_yes"] == pytest.approx(COMBINE)
    assert "comment" in adresse_2
    assert commentaire["on_post"] == 1 and "32.2" in commentaire["text"]
    # La prévision n'apparaît pas dans les journaux publics.
    assert "32.2%" not in capsys.readouterr().out


def test_repetition_publie_dans_la_zone_d_entrainement(monde, monkeypatch):
    demandes = servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    assert main.lancer("repetition") == 0
    assert demandes == [reglages.ZONE_ENTRAINEMENT] and len(monde.envois) == 2


# ------------------------------------------------------- plafond de dépenses


@pytest.mark.parametrize(
    "compteur",
    [
        {"usage": 40.0, "limit_remaining": None},
        {"usage": 55.0, "limit_remaining": None},
        {"usage": 39.9, "limit_remaining": None},  # moins que la réserve éco
        {"usage": 0, "limit_remaining": 0},  # limite de la clé épuisée
    ],
)
@pytest.mark.parametrize("mode, code", [("essai", 1), ("tournoi", 0)])
def test_plafond_atteint_rien_n_est_depense(
    monde, monkeypatch, tmp_path, compteur, mode, code
):
    monkeypatch.setattr(reglages, "ORDRE_DES_ESTIMATIONS", reglages.ORDRE_DES_ESTIMATIONS)
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    sortie = tmp_path / "sortie"
    monkeypatch.setenv("GITHUB_OUTPUT", str(sortie))
    monde.compteur = compteur
    demandes = servir(monkeypatch, {})
    assert main.lancer(mode) == code
    assert demandes == [] and monde.appels == [] and monde.envois == []
    assert sortie.read_text() == "plafond=atteint\n"


@pytest.mark.parametrize(
    "compteur, statut",
    [
        ({"usage": 0, "limit_remaining": None}, 500),
        ({"usage": 0, "limit_remaining": None}, 401),
        ({}, 200),
        ({"usage": None, "limit_remaining": None}, 200),
        ({"usage": "0", "limit_remaining": None}, 200),
        ({"usage": float("nan"), "limit_remaining": None}, 200),
        ({"usage": 0}, 200),
    ],
)
def test_compteur_illisible_rien_n_est_depense(
    monde, monkeypatch, tmp_path, capsys, compteur, statut
):
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    sortie = tmp_path / "sortie"
    monkeypatch.setenv("GITHUB_OUTPUT", str(sortie))
    monde.compteur, monde.statut_compteur = compteur, statut
    servir(monkeypatch, {"minibench": [question_binaire()]})
    assert main.lancer("tournoi") == 1
    assert monde.appels == [] and monde.envois == []
    # Une panne passagère ne doit pas couper les réveils pour de bon.
    assert not sortie.exists()
    assert "illisible" in capsys.readouterr().out


def test_moins_de_questions_pres_du_plafond(monde, monkeypatch):
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    monkeypatch.setenv("ORACLE_TOURNOIS", "1")
    monde.compteur = {"usage": 37.5, "limit_remaining": None}
    servir(monkeypatch, {1: [question_binaire(n) for n in range(1, 6)]})
    assert main.lancer("tournoi") == 0
    previsions = [a for a, _ in monde.envois if a.endswith("/questions/forecast/")]
    assert len(previsions) == 2


def test_appels_bloques_des_que_la_limite_est_depassee(monde, monkeypatch):
    """Si une question coûte bien plus que prévu, les appels suivants sont refusés."""
    monkeypatch.setattr(
        reglages, "PRIX", {m: (1e6, 1e6) for m in reglages.PRIX}
    )
    vraie_pause = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda duree, *a: vraie_pause(0))
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    assert main.lancer("repetition") == 1
    modeles = {m for m, _ in monde.appels}
    # Rien après les recherches, sauf au plus le court résumé qui les suit.
    assert modeles <= {
        reglages.CHERCHEUR,
        reglages.CHERCHEUR_PERPLEXITY,
        reglages.NOM_RECHERCHE_GPT,
        reglages.ASSISTANT,
    }
    assert not modeles & set(reglages.PREVISIONNISTES)
    assert monde.envois == []


def test_bilan_montre_la_depense_et_la_cle_sans_limite(monde, monkeypatch, capsys):
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    main.lancer("essai")
    texte = capsys.readouterr().out
    assert "1.50 $ sur 40.00 $" in texte and "pas de limite" not in texte
    monde.compteur = {"usage": 1.5, "limit_remaining": None}
    main.lancer("essai")
    assert "pas de limite" in capsys.readouterr().out


def test_tous_les_modeles_sont_plafonnes(monde):
    bot = oracle.Oracle()
    assert bot._llms
    for usage in bot._llms:
        assert isinstance(bot.get_llm(usage), budget.LlmPlafonne), usage


# ---------------------------------------------------------------- lancement


def test_cle_manquante_signalee(monde, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert main.lancer("essai") == 1
    assert "OPENROUTER_API_KEY" in capsys.readouterr().out


def test_tournoi_illisible_ne_bloque_pas_l_autre(monde, monkeypatch):
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    monkeypatch.setenv("ORACLE_TOURNOIS", "1,2")
    servir(monkeypatch, {1: RuntimeError("panne"), 2: [question_binaire()]})
    assert main.lancer("tournoi") == 1
    assert len(monde.envois) == 2


def test_tri_par_urgence_sans_doublon():
    tard = question_binaire(1, close_time=DEMAIN + timedelta(days=3))
    tot = question_binaire(2)
    sans_date = question_binaire(3, close_time=None)
    triees = main.trier_les_questions(
        [sans_date, tard, tot, tot], sauter_deja_faites=True, maximum=2
    )
    assert [q.id_of_post for q in triees] == [2, 1]


# ------------------------------------------ plafonds d'Anthropic et d'OpenAI


DIRECTS = sorted(budget.fournisseurs_utilises() & set(reglages.PLAFONDS_DIRECTS))


def lire_fichier_compteur():
    return json.loads(budget.chemin_du_compteur().read_text())


def test_depenses_directes_comptees_et_gardees(monde, monkeypatch):
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    assert main.lancer("essai") == 0
    premier = lire_fichier_compteur()
    assert all(premier[nom] > 0 for nom in DIRECTS) and DIRECTS
    # Le réveil suivant repart du total gardé, même sans l'indication « nouveau ».
    monkeypatch.delenv("ORACLE_COMPTEUR_NOUVEAU")
    assert main.lancer("essai") == 0
    second = lire_fichier_compteur()
    assert second["openai"] == pytest.approx(2 * premier["openai"])


def test_recherches_web_comptees():
    class Usage:
        prompt_tokens = 1_000_000
        completion_tokens = 0
        server_tool_use = {"web_search_requests": 3}

    class Reponse:
        usage = Usage()

    cout = budget.cout_d_un_appel(reglages.CHERCHEUR, Reponse())
    assert cout == pytest.approx(0.10 + 3 * reglages.PRIX_RECHERCHE_WEB)


def test_fichier_compteur_absent_rien_n_est_depense(monde, monkeypatch, capsys):
    monkeypatch.delenv("ORACLE_COMPTEUR_NOUVEAU")
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    assert main.lancer("essai") == 1
    assert monde.appels == [] and "illisible" in capsys.readouterr().out


def test_fichier_compteur_abime_rien_n_est_depense(monde, monkeypatch):
    chemin = budget.chemin_du_compteur()
    chemin.parent.mkdir(parents=True)
    chemin.write_text("{pas du json")
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    assert main.lancer("essai") == 1
    assert monde.appels == []


@pytest.mark.parametrize("nom", DIRECTS)
def test_plafond_direct_atteint_rien_n_est_depense(monde, monkeypatch, tmp_path, nom):
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    sortie = tmp_path / "sortie"
    monkeypatch.setenv("GITHUB_OUTPUT", str(sortie))
    chemin = budget.chemin_du_compteur()
    chemin.parent.mkdir(parents=True)
    # Tous les fournisseurs directs à sec : plus personne pour le mode
    # économique. (Si un seul l'est, l'autre peut prendre le relais.)
    chemin.write_text(json.dumps({n: reglages.PLAFONDS_DIRECTS[n] - 0.5 for n in DIRECTS}))
    demandes = servir(monkeypatch, {})
    assert main.lancer("tournoi") == 0
    assert demandes == [] and monde.appels == []
    assert sortie.read_text() == "plafond=atteint\n"


def test_moins_de_questions_pres_du_plafond_direct(monde, monkeypatch):
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    monkeypatch.setenv("ORACLE_TOURNOIS", "1")
    chemin = budget.chemin_du_compteur()
    chemin.parent.mkdir(parents=True)
    chemin.write_text(json.dumps({"openai": reglages.PLAFONDS_DIRECTS["openai"] - 2.5}))
    servir(monkeypatch, {1: [question_binaire(n) for n in range(1, 6)]})
    assert main.lancer("tournoi") == 0
    previsions = [a for a, _ in monde.envois if a.endswith("/questions/forecast/")]
    assert len(previsions) == 2


def test_appels_directs_bloques_des_le_plafond(monde):
    budget.COMPTEUR_DIRECT.depense = {"openai": reglages.PLAFONDS_DIRECTS["openai"]}
    try:
        llm = oracle.Oracle().get_llm("forecaster_2", "llm")
        with pytest.raises(budget.PlafondFournisseurAtteint):
            asyncio.run(llm._call_litellm("bonjour"))
        assert monde.appels == []
    finally:
        budget.COMPTEUR_DIRECT.depense = {}


def test_bilan_montre_chaque_fournisseur(monde, monkeypatch, capsys):
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    main.lancer("essai")
    texte = capsys.readouterr().out
    assert all(f"({nom})" in texte for nom in DIRECTS) and "(OpenRouter)" in texte
    assert "pendant ce réveil chez openai" in texte


# ------------------------------------------------------------------ journal


def test_journal_une_ligne_par_question_avec_chaque_ia(monde, monkeypatch):
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire(), question_choix()]})
    assert main.lancer("essai") == 0
    lignes = journal.lire(journal.chemin_public())
    assert len(lignes) == 2
    binaire = next(r for r in lignes if r["lien"].endswith("/1"))
    assert binaire["prevision"] == "32.2 %"
    # Chaque estimation est gardée, pas seulement la dernière de chaque modèle.
    assert binaire["Claude : réponse"] == "20.0 % | 20.0 %"
    assert binaire["GPT : réponse"] == "30.0 % | 30.0 % | 30.0 %"
    assert binaire["Gemini : réponse"] == "70.0 %"
    estimations = json.loads(binaire["estimations"])
    assert sorted(e["valeur"] for e in estimations) == [0.2, 0.2, 0.3, 0.3, 0.3, 0.7]
    assert json.loads(binaire["courbe"]) == pytest.approx(0.322, abs=1e-3)
    assert float(binaire["cout total $"]) > 0
    assert float(binaire["cout recherche $"]) > 0
    assert all(float(binaire[f"{n} : coût $"]) > 0 for n in journal.COLONNES_IA)
    total = sum(
        float(binaire[c]) for c in journal.COLONNES if c.endswith("$") and c != "cout total $"
    )
    assert total == pytest.approx(float(binaire["cout total $"]), abs=1e-3)
    choix = next(r for r in lignes if r["lien"].endswith("/2"))
    assert "Blue" in choix["prevision"] and "Red" in choix["Gemini : réponse"]


def test_journal_dates_lisibles(monde, monkeypatch):
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_date()]})
    main.lancer("essai")
    (r,) = journal.lire(journal.chemin_public())
    assert "p10 2027-02-01" in r["Claude : réponse"]
    assert r["prevision"].startswith("p10 2027-") and r["prevision"].count(";") == 5


def test_journal_nombre_final_en_six_percentiles(monde, monkeypatch):
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_nombre()]})
    main.lancer("essai")
    (r,) = journal.lire(journal.chemin_public())
    assert r["prevision"].startswith("p10 ") and r["prevision"].count(";") == 5


def test_journal_tournoi_cache_tant_que_la_question_est_ouverte(monde, monkeypatch):
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    monkeypatch.setenv("ORACLE_TOURNOIS", "1")
    servir(monkeypatch, {1: [question_binaire()]})
    assert main.lancer("tournoi") == 0
    assert journal.lire(journal.chemin_public()) == []
    (attente,) = journal.lire(journal.chemin_attente())
    assert attente["prevision"] == "32.2 %"
    # Une fois la question fermée, la ligne devient publique au réveil suivant.
    attente["fermeture"] = "2020-01-01T00:00:00+00:00"
    journal.ecrire(journal.chemin_attente(), [attente])
    servir(monkeypatch, {1: []})
    monkeypatch.setattr(
        MetaculusClient, "get_question_by_url",
        lambda self, url: type("Q", (), {"resolution_string": "no"})(),
    )
    main.lancer("tournoi")
    assert journal.lire(journal.chemin_attente()) == []
    (public,) = journal.lire(journal.chemin_public())
    assert public["prevision"] == "32.2 %" and public["resultat"] == "no"


def test_journal_en_panne_ne_bloque_pas_le_reveil(monde, monkeypatch, capsys):
    def panne(*_):
        raise OSError("disque plein")

    monkeypatch.setattr(journal, "ranger", panne)
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    assert main.lancer("essai") == 0
    assert "Journal non mis à jour" in capsys.readouterr().out


def test_commentaire_refuse_garde_puis_repose(monde, monkeypatch):
    """Prévision acceptée, commentaire refusé : aucun second dépôt, et le
    commentaire est reposté au réveil suivant."""
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    monkeypatch.setenv("ORACLE_TOURNOIS", "1")
    poster = monde.poster
    refus = {"actif": True}

    def poster_avec_refus(adresse, json=None, **autres):
        if "comment" in adresse and refus["actif"]:
            raise RuntimeError("refusé")
        return poster(adresse, json=json, **autres)

    monkeypatch.setattr(requests, "post", poster_avec_refus)
    servir(monkeypatch, {1: [question_binaire()]})
    main.lancer("tournoi")
    (attente,) = journal.lire(journal.chemin_attente())
    assert attente["depot"] == "ok" and attente["commentaire"].startswith("échec")
    assert attente["post"] == "1" and "32.2" in attente["a_reposter"]
    depots = [a for a, _ in monde.envois if a.endswith("/questions/forecast/")]
    assert len(depots) == 1
    # Réveil suivant : la question est déjà prévue, seul le commentaire repart.
    refus["actif"] = False
    servir(monkeypatch, {1: [question_binaire(already_forecasted=True)]})
    assert main.lancer("tournoi") == 0
    assert [a for a, _ in monde.envois if a.endswith("/questions/forecast/")] == depots
    assert sum("comment" in a for a, _ in monde.envois) == 1
    (attente,) = journal.lire(journal.chemin_attente())
    assert attente["commentaire"] == "ok (reposté)" and attente["a_reposter"] == ""


def test_journal_public_sans_texte_prive(monde, monkeypatch):
    servir(monkeypatch, {reglages.ZONE_ENTRAINEMENT: [question_binaire()]})
    main.lancer("repetition")
    (r,) = journal.lire(journal.chemin_public())
    assert r["depot"] == "ok" and r["commentaire"] == "ok" and r["a_reposter"] == ""


def test_resultats_relus_au_hasard_sans_blocage(monde, monkeypatch):
    lignes = [
        {"lien": f"https://www.metaculus.com/questions/{i}/", "fermeture": "2020-01-01T00:00:00+00:00"}
        for i in range(12)
    ]
    journal.ecrire(journal.chemin_public(), lignes)
    vus = set()

    class Client:
        def get_question_by_url(self, lien):
            vus.add(lien)
            return type("Q", (), {"resolution_string": "yes" if lien.endswith("/11/") else None})()

    for _ in range(10):
        journal.completer_les_resultats(Client())
    assert len(vus) == 12


def test_openrouter_presque_a_sec_mode_economique(monde, monkeypatch, capsys):
    """Moins d'1 $ chez OpenRouter : le bot continue avec GPT seul (OpenAI)."""
    monkeypatch.setattr(reglages, "ORDRE_DES_ESTIMATIONS", reglages.ORDRE_DES_ESTIMATIONS)
    monkeypatch.setenv("ORACLE_ACTIF", "oui")
    monkeypatch.setenv("ORACLE_TOURNOIS", "1")
    monde.compteur = {"usage": 39.5, "limit_remaining": None}
    servir(monkeypatch, {1: [question_binaire()]})
    assert main.lancer("tournoi") == 0
    sortie = capsys.readouterr().out
    assert "Mode économique" in sortie and "presque épuisé" in sortie
    previsions = [m for m, _ in monde.appels if m in reglages.PREVISIONNISTES]
    assert previsions == [GPT] * 3
    assert len([a for a, _ in monde.envois if a.endswith("/questions/forecast/")]) == 1


def test_nombres_moyenne_des_courbes(monde):
    """La courbe finale est la moyenne point par point des six estimations."""
    question = question_nombre()
    rapport = prevoir(question)
    finale = [p.percentile for p in rapport.prediction.get_cdf()]
    # Sans tendance propre, la moyenne de courbes décalées est plus étalée que
    # la médiane : le premier point de la courbe reste au-dessus de 0.
    assert all(b >= a for a, b in zip(finale, finale[1:]))


def test_moyenne_des_courbes_exacte():
    from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile

    q = question_nombre()
    def courbe(decalage):
        return NumericDistribution.from_question(
            [Percentile(value=v + decalage, percentile=p)
             for p, v in zip((0.1, 0.2, 0.4, 0.6, 0.8, 0.9), (10, 20, 30, 40, 50, 60))],
            q,
        )
    a, b = courbe(0), courbe(10)
    m = oracle.moyenne_des_courbes([a, b], q)
    for pa, pb, pm in zip(a.get_cdf(), b.get_cdf(), m.get_cdf()):
        assert pm.percentile == pytest.approx((pa.percentile + pb.percentile) / 2, abs=0.02)


def test_attente_chiffree_et_relue(tmp_path, monkeypatch):
    chemin = tmp_path / "attente" / "attente.csv"
    monkeypatch.setenv("ORACLE_ATTENTE", str(chemin))
    monkeypatch.setenv("METACULUS_TOKEN", "jeton-de-test")
    import journal

    # Un ancien fichier en clair se relit, puis repart chiffré.
    chemin.parent.mkdir(parents=True)
    chemin.write_text("date,question,prevision\n2026-12-19,Q,0.4\n", encoding="utf-8")
    lignes = journal.lire(chemin)
    assert lignes[0]["prevision"] == "0.4"
    journal.ecrire(chemin, lignes)
    brut = chemin.read_bytes()
    assert b"0.4" not in brut and b"question" not in brut
    assert journal.lire(chemin)[0]["prevision"] == "0.4"
    # Le journal public, lui, reste en clair.
    public = tmp_path / "journal.csv"
    journal.ecrire(public, lignes)
    assert b"0.4" in public.read_bytes()


def test_cout_facture_par_openrouter_prioritaire():
    from types import SimpleNamespace

    import budget

    reponse = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=0, cost=0.0321))
    assert budget.cout_d_un_appel("openrouter/anthropic/claude-haiku-5.5:online", reponse) == 0.0321
    sans = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0))
    assert abs(budget.cout_d_un_appel("openrouter/anthropic/claude-haiku-5.5", sans) - 0.10) < 1e-9


def test_rapprochement_openrouter_signale_un_ecart():
    import budget
    import main

    budget.PAR_MODELE.lignes = {"openrouter/x": [1, 0, 0, 0, 0.50]}
    texte = main.rapprocher_openrouter(budget.Budget(10.0, None), budget.Budget(11.2, None))
    assert "1.20 $ au compteur réel" in texte and "0.50 $ estimés" in texte and "⚠️" in texte
    budget.PAR_MODELE.lignes = {}
