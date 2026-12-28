# L'Oracle

Un bot qui répond seul aux questions des tournois de bots de Metaculus.

Pour chaque nouvelle question, il :

1. fait deux recherches web (5 recherches au plus chacune) : l'actualité, puis
   l'historique et les attentes. Perplexity (via OpenRouter) en fait une troisième,
   en complément : si elle échoue, le bot continue sans elle. Au choix, un deuxième
   tour (5 recherches au plus, `DEUXIEME_TOUR`, coupé) cherche ce qui manque encore ;
2. demande une estimation à trois modèles d'IA différents, qui ne se voient pas :
   Claude (clé Anthropic), GPT (clé OpenAI) et Gemini (via OpenRouter) ;
3. combine les trois estimations ;
4. publie la prévision et son explication, uniquement s'il en a le droit.

Deux compléments nourrissent aussi l'étape 1 : une recherche par GPT (recherche web
d'OpenAI, 3 au plus) et la lecture directe des pages citées dans la question (3 au
plus, `pages.py`). S'ils échouent, le bot continue sans eux. Ils se coupent dans
`reglages.py` (`CHERCHEUR_GPT = None`, `LIRE_LES_PAGES_CITEES = False`).

Si deux modèles sur trois échouent, ou si les deux recherches principales échouent, il ne
publie rien et réessaie au réveil suivant tant que la question est ouverte.

## Les trois modes

| Mode | Questions | Publie ? | Comment le lancer |
|---|---|---|---|
| `essai` (par défaut) | zone d'entraînement | **non** | à la main |
| `repetition` | zone d'entraînement, sans score | oui | à la main |
| `tournoi` | saison en cours et MiniBench | oui, si `ORACLE_ACTIF` vaut `oui` | seul, toutes les 20 min |

## Mise en route sur GitHub

1. Crée un dépôt **public** et mets-y ces fichiers, dossier `.github` compris.
   Public, car GitHub y offre le temps de calcul. En privé, un réveil toutes les
   20 minutes dépasserait les 2 000 minutes gratuites par mois.
2. Sur OpenRouter, crée une clé réservée au bot, avec une **limite de crédit de
   40 $** qui ne se renouvelle jamais, et laisse la recharge automatique désactivée.
   C'est la protection la plus sûre : OpenRouter refuse alors toute dépense de plus.
3. Dans `Settings → Secrets and variables → Actions`, onglet **Secrets**, ajoute
   `METACULUS_TOKEN`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY` et `OPENAI_API_KEY`. Les clés vont là et nulle part
   ailleurs : jamais dans un fichier du dépôt.
4. Dans l'onglet **Actions**, ouvre « Essayer l'Oracle », puis **Run workflow**.
   Laisse `essai`. Le résultat et le coût estimé s'affichent sur la page.
5. Refais-le avec `repetition` et vérifie que les prévisions et les explications
   arrivent bien sur le compte du bot.

## Activer

Dans `Settings → Secrets and variables → Actions`, onglet **Variables**,
crée `ORACLE_ACTIF` avec la valeur `oui`. Toute autre valeur met le bot en pause au
réveil suivant, sans interrompre un réveil déjà lancé.

## Arrêter tout de suite

Onglet **Actions**, « ARRÊTER l'Oracle », **Run workflow**. Les réveils sont coupés et
ce qui tourne est interrompu. Pour repartir, le même bouton avec `reprendre`.

## Plafond de dépenses

Trois plafonds, un par fournisseur, essais compris : **40 $** sur OpenRouter,
**20 $** chez Anthropic, **20 $** chez OpenAI (`reglages.py`). S'il reste moins de
1 $ chez Anthropic, Claude passe tout seul par OpenRouter et le bot continue. Pour
OpenRouter, voir plus bas.

Anthropic et OpenAI n'ont pas de compteur lisible avec une clé ordinaire : le bot
calcule lui-même ce qu'il y dépense (jetons x prix de `reglages.py`, plus 0,01 $
par recherche web) et garde le total dans le fichier `depenses.json` de la branche
`compteur` du dépôt. Si ce fichier est illisible, le bot ne fait rien. Ne supprime
pas cette branche : le compteur repartirait de zéro. Par sécurité, mets aussi une
limite de dépense sur ces clés dans les consoles d'Anthropic et d'OpenAI si tu peux.

Pour OpenRouter, le bot s'arrête à **40 $** dépensés au total. Cela
correspond à 50 € tout compris, avec les frais d'OpenRouter, la TVA éventuelle et une
marge sur le taux de change.

- **Avant chaque réveil**, il lit sur OpenRouter ce que la clé a déjà dépensé. Si le
  compteur est illisible, il ne fait rien et réessaie au réveil suivant.
- **Près du plafond**, il prend moins de questions : il garde 1 $ de côté pour chacune.
  Il s'arrête donc un peu avant 40 $.
- **Pendant un réveil**, il refuse tout nouvel appel si la limite est dépassée.
- **Plafond atteint**, il coupe ses réveils et GitHub signale un échec, une seule fois.

Le montant se change dans `reglages.py` (`PLAFOND_DOLLARS`) **et** sur la clé
OpenRouter. Utilise ensuite « ARRÊTER l'Oracle » avec `reprendre`.

⚠️ Le compteur est celui de la clé. Si tu changes de clé, il repart de zéro : baisse
le plafond de ce que l'ancienne a déjà dépensé.

Si une question échoue, le réveil est marqué en rouge et GitHub peut t'envoyer un
e-mail. Un échec isolé n'est pas grave, il est en général rattrapé au réveil suivant.

## Coût

Estimation avant tout essai réel : environ 0,15 $ par question, soit environ 9 $
pour un MiniBench (60 questions) et 45 à 60 $ pour une saison (300 à 400 questions).
Le mode `essai` donnera le vrai chiffre.

À ce prix, 40 $ paient environ 260 questions : assez pour quatre MiniBench, mais
pas tout à fait pour une saison entière. Des crédits gratuits combleraient l'écart.

## À savoir pour la suite du projet

- **Règlement.** Interdit de regarder les prévisions du bot sur des questions
  ouvertes ou à venir, puis de le modifier pour les améliorer. C'est pourquoi
  l'essai se limite à la zone d'entraînement, et pourquoi les journaux du mode
  tournoi ne montrent pas les prévisions.
- **Prix.** Le coût affiché par réveil est calculé avec les prix de `reglages.py`.
  Le plafond, lui, suit le vrai compteur d'OpenRouter. Une question qui échoue est
  repayée à chaque réveil tant qu'elle est ouverte.
- **Changement de saison.** Le numéro de la saison vient de la bibliothèque, figée
  ici sur l'automne 2026 (33121). Pour la suivante, crée la variable
  `ORACLE_TOURNOIS`, par exemple `12345,minibench`. Sinon le bot tournera à vide,
  sans erreur.
- **Arrêt après 60 jours.** GitHub coupe les réveils d'un dépôt public sans
  activité depuis 60 jours. Une saison dure environ quatre mois.
- **Tests.** `uv run pytest` vérifie tout sans réseau, sans clé et sans dépense.

## Origine

Construit sur le modèle officiel de Metaculus, `FallTemplateBot2026`, fourni par la
bibliothèque [forecasting-tools](https://github.com/Metaculus/forecasting-tools)
(licence MIT).
