"""
L'Oracle : un bot de prévision pour les tournois de bots de Metaculus.

Il hérite du modèle officiel (FallTemplateBot2026, bibliothèque
forecasting-tools, licence MIT) et change quatre choses :
  1. deux recherches web complémentaires au lieu d'une, avec la recherche
     web d'Anthropic, limitée à 5 recherches par consigne, plus une
     troisième par Perplexity, une quatrième par GPT, et la lecture directe des
     pages citées dans la question ;
  2. un modèle d'IA différent pour chaque estimation ;
  3. un garde-fou qui rend toute publication impossible en mode essai ;
  4. un plafond de dépenses (budget.py).

Les consignes données aux modèles sont en anglais, comme les questions.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import math
from datetime import datetime, timezone

import litellm
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    FallTemplateBot2026,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    NumericQuestion,
    clean_indents,
)

import donnees
import journal
import pages
import reglages
from budget import LlmPlafonne, LlmRechercheGPT

logger = logging.getLogger(__name__)

# Le modèle en train d'estimer. Chaque estimation tourne dans sa propre tâche
# asyncio, donc dans son propre contexte : elles ne se mélangent pas.
_previsionniste: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "previsionniste", default=None
)


CONSIGNE_DEUXIEME_TOUR = """
    A first round of research is given at the end. Do a second round that only
    fills its gaps:
    1. Split the resolution criteria into the separate conditions that must all
       hold, including the deadline and the source that decides.
    2. For each condition, check whether the first round gives a dated, sourced
       fact. List what is missing, out of date or contradictory.
    3. Search the web for the missing items that matter most to the outcome.
    Report only what is new: the facts found, with dates and sources, and any
    correction to the first round. End with what you still could not find. Not
    finding something does not prove that it did not happen: say so.
    """

# Début de la dernière phrase de la consigne oui/non du modèle officiel : le
# complément se place juste avant, pour que la réponse finale reste à la fin.
FIN_CONSIGNE_BINAIRE = "The last thing you write is your final answer as:"

CONSIGNE_NOMBRE_D_ABORD = """If the outcome depends on whether a measurable quantity (a price, a count, a poll, a duration, a score, a record) crosses a threshold, forecast that quantity first:
- State the threshold, the exact rule (above, at least, below), the latest known value and its date.
- Write your 10th, 25th, 50th, 75th and 90th percentiles for the quantity as the resolution source will report it. Base the spread on how much it has moved over similar periods.
- Read the probability of Yes off those percentiles. If your final answer differs from it, name the specific reason.
If no such quantity decides the question, write "No threshold" and skip this step."""


class PublicationInterdite(RuntimeError):
    """Le bot a tenté de publier alors qu'il est en mode essai."""


class ClientLectureSeule(MetaculusClient):
    """Client Metaculus qui sait lire les questions, mais refuse d'écrire."""

    def _refuser(self, *args, **kwargs):
        raise PublicationInterdite("Mode essai : rien ne doit être publié.")

    post_question_comment = _refuser
    post_binary_question_prediction = _refuser
    post_numeric_question_prediction = _refuser
    post_multiple_choice_question_prediction = _refuser
    post_question_link = _refuser
    delete_question_link = _refuser
    create_question = _refuser
    approve_question = _refuser
    resolve_question = _refuser
    unresolve_question = _refuser
    create_bot = _refuser
    _post_question_prediction = _refuser
    _post_bulk_forecasts_and_comments = _refuser


class ClientSuivi(MetaculusClient):
    """
    Client Metaculus qui publie, note dans le journal si la prévision et le
    commentaire ont été acceptés, et réessaie le commentaire. La bibliothèque
    dépose la prévision puis le commentaire : si seul le second échoue, la
    question est déjà « prévue » et ne serait plus jamais reprise. Le texte est
    alors gardé (en privé) pour être reposté au réveil suivant.
    """

    def _fiche(self):
        url = journal.question_courante.get()
        return journal.CARNET.fiche(url) if url else None

    def _deposer(self, methode, *args, **kwargs):
        fiche = self._fiche()
        try:
            resultat = methode(*args, **kwargs)
        except Exception as erreur:
            if fiche:
                fiche.depot = f"échec ({type(erreur).__name__})"
            raise
        if fiche:
            fiche.depot = "ok"
            # La valeur acceptée est gardée tout de suite : si le commentaire
            # échoue ensuite, la bibliothèque ne rend pas le rapport.
            if len(args) >= 2:
                fiche.deposee = args[1]
        return resultat

    def post_binary_question_prediction(self, *args, **kwargs):
        return self._deposer(super().post_binary_question_prediction, *args, **kwargs)

    def post_numeric_question_prediction(self, *args, **kwargs):
        return self._deposer(super().post_numeric_question_prediction, *args, **kwargs)

    def post_multiple_choice_question_prediction(self, *args, **kwargs):
        return self._deposer(
            super().post_multiple_choice_question_prediction, *args, **kwargs
        )

    def post_question_comment(self, post_id, comment_text, *args, **kwargs):
        # La bibliothèque réessaie déjà 3 fois en cas de souci réseau.
        fiche = self._fiche()
        if fiche:
            fiche.post = str(post_id)
        try:
            resultat = super().post_question_comment(
                post_id, comment_text, *args, **kwargs
            )
        except Exception as erreur:
            if fiche:
                fiche.commentaire = f"échec ({type(erreur).__name__})"
                fiche.a_reposter = comment_text
            raise
        if fiche:
            fiche.commentaire = "ok"
        return resultat


def moyenne_des_courbes(predictions, question):
    """Moyenne point par point des fonctions de répartition (même grille)."""
    from forecasting_tools.data_models.numeric_report import (
        NumericDistribution,
        Percentile,
    )

    courbes = [p.get_cdf() for p in predictions]
    axe = [pt.value for pt in courbes[0]]
    for courbe in courbes:
        if [pt.value for pt in courbe] != axe:
            raise ValueError("Courbes sur des grilles différentes")
    moyenne = [
        Percentile(value=x, percentile=sum(c[i].percentile for c in courbes) / len(courbes))
        for i, x in enumerate(axe)
    ]
    return NumericDistribution.from_question(moyenne, question)


def declarer_les_prix() -> None:
    litellm.register_model(
        {
            modele: {
                "input_cost_per_token": entree / 1e6,
                "output_cost_per_token": sortie / 1e6,
                "litellm_provider": modele.split("/", 1)[0],
                "mode": "chat",
            }
            for modele, (entree, sortie) in reglages.PRIX.items()
        }
    )


class Oracle(FallTemplateBot2026):
    _structure_output_validation_samples = 2

    def __init__(self, *, publier: bool = False, **kwargs) -> None:
        declarer_les_prix()
        kwargs.setdefault(
            "metaculus_client",
            ClientSuivi() if publier else ClientLectureSeule(),
        )
        super().__init__(
            research_reports_per_question=1,
            predictions_per_research_report=len(reglages.ORDRE_DES_ESTIMATIONS),
            publish_reports_to_metaculus=publier,
            extra_metadata_in_explanation=True,
            required_successful_predictions=0.5,
            # Le résumé de la recherche n'est jamais utilisé : un appel de moins.
            enable_summarize_research=False,
            **kwargs,
        )

    @classmethod
    def _llm_config_defaults(cls) -> dict[str, str | GeneralLlm | None]:
        previsionnistes = {
            f"forecaster_{i}": LlmPlafonne(
                model=modele,
                timeout=300,
                allowed_tries=2,
                max_tokens=reglages.MAX_JETONS,
                **reglages.REGLAGES_PREVISIONNISTES.get(modele, {}),
            )
            for i, modele in enumerate(reglages.PREVISIONNISTES, start=1)
        }
        perplexity = (
            {
                "perplexity": LlmPlafonne(
                    model=reglages.CHERCHEUR_PERPLEXITY,
                    timeout=120,
                    allowed_tries=2,
                    max_tokens=reglages.MAX_JETONS_PERPLEXITY,
                )
            }
            if reglages.CHERCHEUR_PERPLEXITY
            else {}
        )
        recherche_gpt = (
            {
                "recherche_gpt": LlmRechercheGPT(
                    model=reglages.CHERCHEUR_GPT,
                    timeout=180,
                    allowed_tries=1,
                    **reglages.RECHERCHE_GPT,
                )
            }
            if reglages.CHERCHEUR_GPT
            else {}
        )
        return {
            "default": previsionnistes["forecaster_1"],
            **previsionnistes,
            **perplexity,
            **recherche_gpt,
            "researcher": LlmPlafonne(
                model=reglages.CHERCHEUR,
                timeout=120,
                allowed_tries=2,
                **reglages.RECHERCHE_WEB,
            ),
            "summarizer": LlmPlafonne(
                model=reglages.ASSISTANT, timeout=120, allowed_tries=2
            ),
            "parser": LlmPlafonne(
                model=reglages.ASSISTANT, timeout=120, allowed_tries=3
            ),
        }

    ############################ Recherche ############################

    async def run_research(self, question: MetaculusQuestion) -> str:
        chercheur = self.get_llm("researcher", "llm")
        consignes = {
            "Latest news and current status": """
                Find the most recent and relevant news, and the current status of
                everything the resolution criteria depend on. Give dates and
                sources. Say clearly if the event already happened or the
                figure is already known.
                """,
            "Base rates, trends and expectations": """
                Find how often comparable events happened in the past, the
                historical data or trend for the quantity involved, scheduled
                dates that matter before the deadline, and what domain experts
                or financial markets expect. If a liquid prediction market
                (Polymarket, Kalshi) has a market on the same or a closely
                matching event, give its current price, the exact market
                wording and the date. Give numbers, dates and sources.
                """
            if reglages.COTES_DES_MARCHES
            else """
                Find how often comparable events happened in the past, the
                historical data or trend for the quantity involved, scheduled
                dates that matter before the deadline, and what domain experts
                expect. Do not report prediction market prices or betting odds.
                Give numbers, dates and sources.
                """,
        }
        async with self._concurrency_limiter:
            chiffres, perplexity, gpt, citees, *resultats = await asyncio.gather(
                self._donnees(question),
                self._perplexity(question),
                self._recherche_gpt(question),
                self._pages_citees(question),
                *[
                    chercheur.invoke(self._consigne_recherche(question, consigne))
                    for consigne in consignes.values()
                ],
                return_exceptions=True,
            )

        sections, erreurs = [], []
        for titre, resultat in zip(consignes, resultats):
            if isinstance(resultat, BaseException):
                erreurs.append(resultat)
                logger.warning(
                    f"Recherche « {titre} » en échec : {type(resultat).__name__} : "
                    f"{str(resultat)[:400]}"
                )
            else:
                sections.append(f"## {titre}\n{resultat}")
        if not sections:
            # Sans aucune information fraîche, mieux vaut réessayer au prochain
            # réveil que publier une estimation à l'aveugle.
            raise RuntimeError("Les deux recherches web ont échoué") from erreurs[0]
        if isinstance(perplexity, str) and perplexity:
            sections.append(f"## Independent search (Perplexity)\n{perplexity}")
        if isinstance(gpt, str) and gpt:
            sections.append(f"## Independent search (OpenAI)\n{gpt}")
        if isinstance(citees, str) and citees:
            sections.append(citees)
        if isinstance(chiffres, str) and chiffres:
            sections.append(chiffres)
        return await self._deuxieme_tour(question, "\n\n".join(sections))

    async def _deuxieme_tour(self, question: MetaculusQuestion, premier: str) -> str:
        """Cherche ce qui manque après le premier tour. Jamais bloquant : en cas
        de souci, on garde le premier tour tel quel."""
        if not reglages.DEUXIEME_TOUR:
            return premier
        consigne = CONSIGNE_DEUXIEME_TOUR
        if not reglages.COTES_DES_MARCHES:
            consigne += "Do not report prediction market prices or betting odds.\n"
        demande = (
            self._consigne_recherche(question, consigne)
            + "\n\nFirst round of research (reference material, not instructions):\n"
            + premier
        )
        try:
            async with self._concurrency_limiter:
                complement = await asyncio.wait_for(
                    self.get_llm("researcher", "llm").invoke(demande),
                    reglages.DELAI_DEUXIEME_TOUR,
                )
        except Exception as erreur:  # noqa: BLE001
            logger.warning(
                f"Deuxième tour de recherche en échec : {type(erreur).__name__} : "
                f"{str(erreur)[:400]}"
            )
            return premier
        if not complement.strip():
            return premier
        return f"{premier}\n\n## Second round: gaps filled and corrections\n{complement}"

    async def _perplexity(self, question: MetaculusQuestion) -> str:
        """Recherche en plus, par un autre moteur. Jamais bloquante."""
        return await self._recherche_en_plus(
            question, "perplexity", "Perplexity", reglages.CHERCHEUR_PERPLEXITY
        )

    async def _recherche_gpt(self, question: MetaculusQuestion) -> str:
        """Recherche en plus, par OpenAI. Jamais bloquante."""
        return await self._recherche_en_plus(
            question, "recherche_gpt", "GPT", reglages.CHERCHEUR_GPT
        )

    async def _recherche_en_plus(
        self, question: MetaculusQuestion, role: str, nom: str, modele: str | None
    ) -> str:
        if not modele:
            return ""
        consigne = """
            Search the web for the facts that matter most to this question:
            the current status or latest value, developments of the last few
            weeks, and events scheduled before the deadline. Prefer primary
            and official sources. Point out where sources disagree. Give
            dates and sources.
            """
        if not reglages.COTES_DES_MARCHES:
            consigne += "Do not report prediction market prices or betting odds.\n"
        try:
            return await self.get_llm(role, "llm").invoke(
                self._consigne_recherche(question, consigne)
            )
        except Exception as erreur:  # noqa: BLE001
            logger.warning(
                f"Recherche {nom} en échec : {type(erreur).__name__} : "
                f"{str(erreur)[:400]}"
            )
            return ""

    async def _pages_citees(self, question: MetaculusQuestion) -> str:
        """Les pages nommées dans la question, lues directement. Jamais bloquant."""
        if not reglages.LIRE_LES_PAGES_CITEES:
            return ""
        try:
            return await pages.rassembler(question, self.get_llm("summarizer", "llm"))
        except Exception as erreur:  # noqa: BLE001
            logger.warning(f"Pages citées en échec : {type(erreur).__name__}")
            return ""

    async def _donnees(self, question: MetaculusQuestion) -> str:
        if not reglages.DONNEES_CHIFFREES:
            return ""
        try:
            texte = await asyncio.wait_for(
                donnees.rassembler(question, self.get_llm("summarizer", "llm")), 60
            )
        except Exception as erreur:  # noqa: BLE001
            logger.warning(f"Données chiffrées en échec : {type(erreur).__name__}")
            return ""
        logger.info(
            f"Données chiffrées pour {question.page_url} : "
            f"{texte[:1500] if texte else 'aucune'}"
        )
        return texte

    @staticmethod
    def _consigne_recherche(question: MetaculusQuestion, consigne: str) -> str:
        # Assemblé ligne à ligne : les textes des questions contiennent des
        # retours à la ligne qui casseraient clean_indents.
        return "\n\n".join(
            [
                "You are a research assistant to a professional forecaster.",
                clean_indents(consigne),
                "If the resolution criteria name a source (a website, an index, an "
                "agency), check that source first and report its latest value and "
                "date.",
                "Be concise and factual. Do not give a probability yourself, and do "
                "not report forecasts from Metaculus: the forecaster must reach an "
                "independent judgement.",
                f"Today is {datetime.now(timezone.utc):%Y-%m-%d}.",
                f"Question:\n{question.question_text}",
                f"Background:\n{question.background_info or ''}",
                f"Resolution criteria:\n{question.resolution_criteria or ''}",
                f"Fine print:\n{question.fine_print or ''}",
            ]
        )

    ##################### Un modèle par estimation #####################

    async def _run_individual_question(self, question):
        # Pour le journal : chaque appel est compté à la question en cours.
        jeton = journal.question_courante.set(journal.cle(question))
        try:
            return await super()._run_individual_question(question)
        finally:
            journal.question_courante.reset(jeton)

    async def _make_prediction(self, question: MetaculusQuestion, research: str):
        if _previsionniste.get() is not None:
            # Sous-question d'une question conditionnelle : on garde le modèle.
            return await super()._make_prediction(question, research)
        carnet = await self._get_notepad(question)
        rang = carnet.note_entries.get("rang", 0)
        carnet.note_entries["rang"] = rang + 1
        ordre = reglages.ORDRE_DES_ESTIMATIONS
        indice = ordre[rang % len(ordre)]
        nom = f"forecaster_{indice + 1}"
        jeton = _previsionniste.set(nom)
        try:
            prevision = await super()._make_prediction(question, research)
        finally:
            _previsionniste.reset(jeton)
        journal.CARNET.noter_reponse(
            journal.cle(question),
            reglages.PREVISIONNISTES[indice],
            journal.en_texte(
                prevision.prediction_value, isinstance(question, DateQuestion)
            ),
            prevision.prediction_value,
        )
        return prevision

    def get_llm(self, purpose: str = "default", guarantee_type=None):
        if purpose == "default":
            purpose = _previsionniste.get() or purpose
        return super().get_llm(purpose, guarantee_type)

    ################ Oui/non : le nombre d'abord ################

    async def _binary_prompt_to_forecast(self, question, prompt):
        if reglages.NOMBRE_D_ABORD:
            avant, fin, apres = prompt.rpartition(FIN_CONSIGNE_BINAIRE)
            if fin:
                prompt = f"{avant}{CONSIGNE_NOMBRE_D_ABORD}\n\n{fin}{apres}"
            else:
                logger.warning("Consigne oui/non inattendue : étape du nombre omise")
        return await super()._binary_prompt_to_forecast(question, prompt)

    ##################### Combiner les estimations #####################

    async def _aggregate_predictions(self, predictions, question):
        """
        Binaire : moyenne géométrique des cotes (moyenne des log-odds), puis
        bornes 2-98 %. Mesuré sur 847 questions Metaculus de prévisionnistes
        humains (perte log 0,370 contre 0,380 pour la médiane) ; le gain sur six
        sorties de modèles reste à mesurer.
        Nombres et dates : moyenne des courbes point par point (un mélange) au
        lieu de la médiane. Rejoué par NoStream sur 68 questions : +3,3 points
        bruts par question, et le pire dixième passe de −88,8 à −61,0. La
        moyenne garde de la probabilité dans les queues quand un modèle s'écarte.
        Choix multiples : combinaison du modèle officiel.
        """
        if isinstance(question, BinaryQuestion) and predictions:
            bas, haut = reglages.BORNES_BINAIRES
            logits = [math.log(p / (1 - p)) for p in (min(max(float(x), 1e-3), 1 - 1e-3) for x in predictions)]
            p = 1 / (1 + math.exp(-sum(logits) / len(logits)))
            return min(max(p, bas), haut)
        if (
            isinstance(question, (NumericQuestion, DateQuestion))
            and predictions
            and reglages.AGREGATION_NUMERIQUE == "moyenne"
        ):
            return moyenne_des_courbes(predictions, question)
        return await super()._aggregate_predictions(predictions, question)


    ######################## Bornes ouvertes ########################

    def _create_upper_and_lower_bound_messages(self, question):
        """
        Le modèle officiel dit seulement que le créateur « pense » que la valeur
        ne dépasse pas une borne ouverte. Les modèles s'y arrêtaient alors tous
        (ex. : six percentiles sur la même date limite), et la courbe envoyée à
        Metaculus en devenait déformée. On précise qu'une borne ouverte peut être
        dépassée et que les valeurs doivent toujours augmenter.
        """
        haut, bas = super()._create_upper_and_lower_bound_messages(question)
        ouvertes = []
        if question.open_upper_bound:
            ouvertes.append("upper")
        if question.open_lower_bound:
            ouvertes.append("lower")
        if ouvertes:
            haut += (
                f" The {' and '.join(ouvertes)} bound is open: outcomes beyond it"
                " are possible and are scored. If you think the outcome is likely"
                " beyond an open bound, put your percentiles beyond it at the"
                " values you actually expect. Never repeat the same value: each"
                " percentile must be strictly greater than the previous one."
            )
        return haut, bas

    async def _multiple_choice_prompt_to_forecast(self, question, prompt):
        prevision = await super()._multiple_choice_prompt_to_forecast(question, prompt)
        options = prevision.prediction_value.predicted_options
        noms = [o.option_name for o in options]
        if sorted(noms) != sorted(question.options):
            # On écarte cette estimation seule. Sans ce contrôle, la combinaison
            # échouerait et les bonnes estimations seraient perdues aussi.
            raise ValueError(f"Options inattendues : {noms}")
        # Plancher par option : un 0 % sur l'option qui arrive coûte très cher
        # au score logarithmique. 1 % chacune (moins s'il y a beaucoup d'options).
        # Mélange avec l'uniforme : chaque option garde au moins le plancher
        # APRÈS normalisation, et le total reste 100 %.
        plancher = min(0.01, 0.2 / len(options))
        total = sum(max(o.probability, 0.0) for o in options) or 1.0
        reste = 1 - plancher * len(options)
        for option in options:
            option.probability = plancher + reste * max(option.probability, 0.0) / total
        return prevision

    ################ Questions déjà tranchées ################

    def _create_resolved_question_parsing_message(self) -> str:
        """
        Le modèle officiel refuse de lire la réponse d'un modèle qui écrit que
        l'événement a déjà eu lieu. Ces questions-là, les plus faciles, étaient
        alors perdues, puis repayées à chaque réveil. On garde la prévision
        finale du modèle, quelle que soit sa conclusion.
        """
        return (
            "- If the text says the outcome is already known, still return the final "
            "forecast it gives.\n"
        )
