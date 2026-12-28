"""
Les réglages de l'Oracle. C'est le seul fichier à modifier pour changer
de modèle, de rythme ou de tournoi.
"""

import json
import os
from pathlib import Path

# Plafonds des clés Anthropic et OpenAI, en dollars, essais compris. Ces
# fournisseurs n'ont pas de compteur lisible avec une clé ordinaire : le bot
# compte lui-même (jetons x PRIX, plus les recherches web) et garde le total
# dans la branche « compteur » du dépôt. 40 + 20 + 20 = 80 $, soit moins de
# 100 € tout compris.
PLAFONDS_DIRECTS = {"anthropic": 20.0, "openai": 20.0}

# Somme mise de côté pour chaque question lancée. C'est volontairement bien plus
# que le coût attendu (0,15 $) : le bot s'arrête avant le plafond, pas après.
RESERVE_PAR_QUESTION = 1.0


def anthropic_epuise() -> bool:
    """Vrai s'il reste moins que la réserve d'une question chez Anthropic, d'après
    le compteur du bot. Compteur illisible : faux, et budget.py arrête tout."""
    chemin = Path(os.getenv("ORACLE_COMPTEUR", "compteur/depenses.json"))
    try:
        depense = float(json.loads(chemin.read_text(encoding="utf-8"))["anthropic"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return PLAFONDS_DIRECTS["anthropic"] - depense < RESERVE_PAR_QUESTION


# Chaque modèle de cette liste fait sa propre estimation, sans voir les autres.
# Trois fabricants différents : ils ne se trompent pas tous de la même façon.
# GPT passe directement par la clé OpenAI, Gemini par OpenRouter.
# Claude (estimations et recherche web) passe par la clé Anthropic dès que le
# secret est fourni (ANTHROPIC_API_KEY, ou CLAUDE_API_KEY : les workflows
# passent l'un ou l'autre sous le nom ANTHROPIC_API_KEY), sinon par OpenRouter.
# Sans clé, rien ne change : le bot ne s'arrête pas faute de clé Anthropic.
# Quand le budget Anthropic ne permet plus une question entière, Claude repasse
# aussi par OpenRouter, pour ne rater aucune question (CLAUDE_RELAYE).
CLE_ANTHROPIC = bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
CLAUDE_RELAYE = CLE_ANTHROPIC and anthropic_epuise()
CLAUDE_EN_DIRECT = CLE_ANTHROPIC and not CLAUDE_RELAYE

PREVISIONNISTES = [
    "anthropic/claude-sonnet-5-5"
    if CLAUDE_EN_DIRECT
    else "openrouter/anthropic/claude-sonnet-5.5",
    "openai/gpt-6.2-sol",
    "openrouter/google/gemini-4-hydrogen",
]

# Réglages propres à un prévisionniste. GPT réfléchit peu par défaut (75 jetons
# de réflexion par estimation au banc du 18/12/2026, 339 en « high ») ; les
# bilans publiés favorisent les modèles qui réfléchissent. Coût : +0,003 $.
# Claude (réflexion adaptative) et Gemini (déjà ~2 000 jetons) ne changent pas.
REGLAGES_PREVISIONNISTES = {
    "openai/gpt-6.2-sol": {"reasoning_effort": "high"},
}

# Estimations par prévisionniste. Une seule estimation est très variable ; les
# bots gagnants en combinent bien plus (~28 appels par question en moyenne).
# Les estimations en plus vont à GPT (payé par OpenAI, budget peu entamé) et à
# Claude ; Gemini, le plus cher et pas meilleur au banc, n'en fait qu'une.
ESTIMATIONS_PAR_MODELE = {
    PREVISIONNISTES[0]: 2,
    PREVISIONNISTES[1]: 3,
    PREVISIONNISTES[2]: 1,
}
# Ordre des estimations : chaque modèle à tour de rôle tant qu'il lui en reste.
ORDRE_DES_ESTIMATIONS = [
    i
    for tour in range(max(ESTIMATIONS_PAR_MODELE.values()))
    for i, m in enumerate(PREVISIONNISTES)
    if tour < ESTIMATIONS_PAR_MODELE[m]
]

# Bornes de la prévision binaire finale. 99 % au lieu de 98 % rapporte +1 pt si
# c'est juste et coûte -69 pts si c'est faux (score logarithmique).
BORNES_BINAIRES = (0.02, 0.98)

# Cherche sur le web (deux recherches par question) : Claude Haiku avec la
# recherche web d'Anthropic, directement chez Anthropic. Un petit modèle suffit
# pour rassembler des faits, et coûte peu.
# En direct : au plus 5 recherches web par consigne (« medium »), donc 10 par
# question. Le premier essai en faisait environ 13 : c'était le plus gros poste.
# Par OpenRouter : « :online » avec la recherche du fabricant (« native »), sans
# limite du nombre de recherches.
if CLAUDE_EN_DIRECT:
    CHERCHEUR = "anthropic/claude-haiku-5-5"
    RECHERCHE_WEB = {"web_search_options": {"search_context_size": "medium"}}
else:
    CHERCHEUR = "openrouter/anthropic/claude-haiku-5.5:online"
    RECHERCHE_WEB = {"extra_body": {"plugins": [{"id": "web", "engine": "native"}]}}

# Deuxième tour de recherche : le chercheur relit ce que le premier tour a
# trouvé, repère ce qui manque pour chaque condition de la question et va le
# chercher (5 recherches web au plus en direct, donc 0,05 $ plus les jetons).
# Complément : s'il échoue ou dépasse le délai, le bot continue sans lui. Coupé
# en mode économique.
# Coupé le 28/12/2026 : aucun gain visible sur 20 anciennes questions oui/non
# (-4,5 points, erreur type 3,3), pour un coût plus élevé. True pour le rallumer.
DEUXIEME_TOUR = False
DELAI_DEUXIEME_TOUR = 240  # secondes, reprise comprise

# Oui/non qui dépend d'un nombre (« dépassera-t-il 30 % ? ») : le modèle prévoit
# d'abord le nombre, puis en tire la probabilité. Même appel, presque gratuit.
# Coupé le 28/12/2026, même test que ci-dessus. True pour le rallumer.
NOMBRE_D_ABORD = False

# Troisième recherche, par un autre moteur : Perplexity Sonar, par OpenRouter.
# Son index diffère de celui d'Anthropic, il peut donc trouver d'autres sources.
# C'est un complément : s'il échoue, le bot continue avec les deux autres.
# Mettre None pour s'en passer.
CHERCHEUR_PERPLEXITY = "openrouter/perplexity/sonar"
# Longueur maximale de sa réponse, relue ensuite par chaque prévisionniste.
MAX_JETONS_PERPLEXITY = 3_000

# Quatrième recherche : GPT avec la recherche web d'OpenAI, payée par la clé
# OpenAI. Au plus 3 recherches par question et peu de réflexion, pour borner le
# coût. Un complément, comme Perplexity. None pour s'en passer.
CHERCHEUR_GPT = "openai/gpt-6.2-sol"
RECHERCHE_GPT = {
    "tools": [{"type": "web_search", "search_context_size": "low"}],
    "max_tool_calls": 3,
    "reasoning": {"effort": "low"},
    "max_output_tokens": 4_000,
}
# Nom de cette recherche dans les bilans et le journal : c'est le même modèle que
# le prévisionniste GPT, il ne faut pas mélanger leurs coûts.
NOM_RECHERCHE_GPT = "openai/gpt-6.2-sol (recherche web)"

# Pages citées dans la question (pages.py) : le bot les ouvre lui-même et
# l'assistant en relève les chiffres utiles. Moins d'un centime par question.
LIRE_LES_PAGES_CITEES = True
MAX_PAGES_CITEES = 3
MAX_CARACTERES_PAGE = 40_000
DELAI_PAGES = 60  # secondes par page, relevé compris

# Prix d'une recherche web d'Anthropic, en dollars (10 $ les 1 000).
PRIX_RECHERCHE_WEB = 0.01

# Petit modèle bon marché : résume et met les réponses au bon format.
ASSISTANT = "openrouter/anthropic/claude-haiku-5.5"

# Longueur maximale d'une réponse, pour borner le coût d'une estimation.
MAX_JETONS = 12_000

# Prix en dollars par million de jetons (entrée, sortie), relevés sur
# openrouter.ai le 17/12/2026. La bibliothèque ne les connaît pas tous : sans
# eux, elle afficherait un coût de 0. Servent à estimer, pas à payer.
# La recherche web d'Anthropic coûte en plus environ 0,01 $ par recherche : ce
# montant n'apparaît pas ici, mais il est bien compté par le compteur
# d'OpenRouter, qui fait foi pour le plafond (budget.py).
PRIX = {
    "anthropic/claude-sonnet-5-5": (2.00, 10.00),
    "openai/gpt-6.2-sol": (2.00, 10.00),
    "openrouter/google/gemini-4-hydrogen": (1.50, 7.50),
    "anthropic/claude-haiku-5-5": (0.10, 0.50),
    "openrouter/anthropic/claude-sonnet-5.5": (2.00, 10.00),
    "openrouter/anthropic/claude-haiku-5.5:online": (0.10, 0.50),
    "openrouter/anthropic/claude-haiku-5.5": (0.10, 0.50),
    # Relevé le 21/12/2026. Perplexity peut facturer en plus chaque requête : ce
    # montant est compris dans le coût renvoyé par OpenRouter, que le bot utilise.
    "openrouter/perplexity/sonar": (1.00, 1.00),
    # Banc d'essai seulement (relevé le 17/12/2026).
    "openrouter/anthropic/claude-opus-5.5": (4.00, 20.00),
}

# Dépense totale autorisée, en dollars, depuis la création de la clé OpenRouter,
# essais compris. Tu as fixé 50 € tout compris. Le 16/12/2026, 1 € = 1,07 $ : 40 $
# de crédits coûtent au plus 47 € avec les 5,5 % de frais d'OpenRouter et 20 % de
# TVA si elle s'applique. Le reste couvre une baisse de l'euro.
PLAFOND_DOLLARS = 40.0

# Clé à fournir pour chaque fournisseur (Secrets GitHub).
CLES = {
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}

# Zone d'entraînement officielle : une question de chaque type, sans score.
ZONE_ENTRAINEMENT = "bot-testing-area"

# Nombre maximal de questions traitées à chaque réveil. Les questions qui
# ferment le plus tôt passent d'abord, le reste attend le réveil suivant.
MAX_QUESTIONS_ESSAI = 6
MAX_QUESTIONS_TOURNOI = 8

# Données chiffrées ajoutées à la recherche (donnees.py) : cours et volatilité,
# séries économiques officielles, cotes Polymarket. Sans clé, sans compte.
DONNEES_CHIFFREES = True

# Cotes des marchés de prédiction (données et recherche). Coupé seulement au
# banc en direct, qui note le bot contre ces mêmes cotes.
COTES_DES_MARCHES = True

# Mode économique : quand OpenRouter approche de son plafond (moins de
# RESERVE_PAR_QUESTION), le bot ne s'arrête pas. Seul le prévisionniste payé
# directement (GPT, chez OpenAI) estime, 3 fois ; OpenRouter ne paie plus que la
# recherche web, environ 0,05 $ par question. Une question ratée vaut 0 point.
RESERVE_ECO_OPENROUTER = 0.15
ESTIMATIONS_ECO = 3
# Sous ce reste, chez un fournisseur, le bilan de chaque réveil prévient.
ALERTE_DOLLARS = 5.0

# Combinaison des estimations pour les nombres et les dates : « moyenne » des
# courbes (mélange) ou « mediane » (modèle officiel). Le journal garde chaque
# estimation : les deux se comparent après coup (rejouer.py).
AGREGATION_NUMERIQUE = "moyenne"
