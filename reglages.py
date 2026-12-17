"""
Les réglages de l'Oracle. C'est le seul fichier à modifier pour changer
de modèle, de rythme ou de tournoi.
"""

# Chaque modèle de cette liste fait sa propre estimation, sans voir les autres.
# Trois fabricants différents : ils ne se trompent pas tous de la même façon.
PREVISIONNISTES = [
    "openrouter/anthropic/claude-sonnet-5.5",
    "openrouter/openai/gpt-6.2-sol",
    "openrouter/google/gemini-4-hydrogen",
]

# Cherche sur le web (deux recherches par question). C'est Claude Haiku avec
# la recherche web d'Anthropic (« :online » sur OpenRouter) : les crédits offerts
# par Metaculus la couvrent, alors qu'ils ne couvrent pas Perplexity. Un petit
# modèle suffit pour rassembler des faits, et coûte peu.
CHERCHEUR = "openrouter/anthropic/claude-haiku-5.5:online"

# Oblige OpenRouter à utiliser la recherche du fabricant du modèle (« native »).
# Sans ça, il pourrait passer par Exa, que les crédits offerts ne couvrent pas.
RECHERCHE_WEB = {"plugins": [{"id": "web", "engine": "native"}]}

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
    "openrouter/anthropic/claude-sonnet-5.5": (2.00, 10.00),
    "openrouter/openai/gpt-6.2-sol": (2.00, 10.00),
    "openrouter/google/gemini-4-hydrogen": (1.50, 7.50),
    "openrouter/anthropic/claude-haiku-5.5:online": (0.10, 0.50),
    "openrouter/anthropic/claude-haiku-5.5": (0.10, 0.50),
}

# Dépense totale autorisée, en dollars, depuis la création de la clé OpenRouter,
# essais compris. Tu as fixé 50 € tout compris. Le 16/12/2026, 1 € = 1,07 $ : 40 $
# de crédits coûtent au plus 47 € avec les 5,5 % de frais d'OpenRouter et 20 % de
# TVA si elle s'applique. Le reste couvre une baisse de l'euro.
PLAFOND_DOLLARS = 40.0

# Somme mise de côté pour chaque question lancée. C'est volontairement bien plus
# que le coût attendu (0,15 $) : le bot s'arrête avant le plafond, pas après.
RESERVE_PAR_QUESTION = 1.0

# Zone d'entraînement officielle : une question de chaque type, sans score.
ZONE_ENTRAINEMENT = "bot-testing-area"

# Nombre maximal de questions traitées à chaque réveil. Les questions qui
# ferment le plus tôt passent d'abord, le reste attend le réveil suivant.
MAX_QUESTIONS_ESSAI = 6
MAX_QUESTIONS_TOURNOI = 8
