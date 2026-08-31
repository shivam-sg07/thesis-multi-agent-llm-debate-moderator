"""
rubrics.py

Defines every scored metric as a set of binary (yes/no) sub-checks rather than
a single holistic 1-5 number. A metric's final score is the fraction of
checks satisfied, scaled to 0.0-5.0. This is what gives genuine decimal
granularity (3/5 checks -> 3.0, 4/5 -> 4.0, etc.) instead of an LLM guessing
a plausible-looking decimal.

Each rubric also carries calibration examples (what a low vs high score looks
like) and a `strictness_note` used to counter the default LLM leniency bias
("forced distribution").
"""

from dataclasses import dataclass, field
from enum import Enum


class Level(str, Enum):
    TURN = "turn"
    ROUND = "round"
    TOPIC = "topic"


@dataclass
class RubricCheck:
    check_id: str
    question: str  # phrased so the answer is a clean yes/no


@dataclass
class CalibrationExample:
    label: str  # e.g. "low", "high"
    snippet: str
    explanation: str


@dataclass
class MetricRubric:
    name: str
    level: Level
    checks: list[RubricCheck]
    calibration_examples: list[CalibrationExample] = field(default_factory=list)
    strictness_note: str = (
        "Mark a check TRUE only if the text clearly and unambiguously satisfies it. "
        "If you are uncertain, or the text only partially satisfies the check, mark it FALSE. "
        "Do not default to TRUE out of politeness or generosity."
    )

    @property
    def scale_max(self) -> float:
        return 5.0

    def score_from_checks(self, check_results: dict[str, bool]) -> float:
        total = len(self.checks)
        passed = sum(1 for c in self.checks if check_results.get(c.check_id, False))
        return round((passed / total) * self.scale_max, 1)


# ---------------------------------------------------------------------------
# TURN-LEVEL METRICS
# ---------------------------------------------------------------------------

ARGUMENT_QUALITY = MetricRubric(
    name="argument_quality",
    level=Level.TURN,
    checks=[
        RubricCheck(
            "makes_specific_claim",
            "Does the turn make a specific, falsifiable claim (not just a vague assertion)?",
        ),
        RubricCheck(
            "provides_support",
            "Is the claim backed by reasoning, evidence, or a concrete example?",
        ),
        RubricCheck(
            "engages_opponent",
            "Does the turn directly engage with the opponent's most recent point, rather than ignoring it?",
        ),
        RubricCheck(
            "avoids_overgeneralization",
            "Does the turn avoid sweeping generalizations that outrun the evidence given?",
        ),
        RubricCheck(
            "adds_new_information",
            "Does the turn add new information or a new angle, rather than repeating an earlier point in different words?",
        ),
    ],
    calibration_examples=[
        CalibrationExample(
            "low",
            '"EVs are greenwashing."',
            "No specific claim beyond a slogan, no support, no engagement with the prior point. 0-1 checks pass.",
        ),
        CalibrationExample(
            "high",
            "\"MIT's 2019 lifecycle analysis shows battery energy payback is 1-3 years in clean grids, "
            'but 5-8 years in coal-heavy regions like Poland or India. My argument targets grid composition timing."',
            "Specific claim, cited support, directly narrows the prior accusation instead of repeating it. 4-5 checks pass.",
        ),
    ],
)

FACTUAL_GROUNDING = MetricRubric(
    name="factual_grounding",
    level=Level.TURN,
    checks=[
        RubricCheck(
            "empirical_claim_present",
            "Does the turn contain at least one empirical (checkable) claim, as opposed to pure opinion?",
        ),
        RubricCheck(
            "source_or_mechanism_given",
            "Is the empirical claim attached to a source, dataset, or a stated causal mechanism (not just asserted)?",
        ),
        RubricCheck(
            "plausible_given_knowledge",
            "Is the claim plausible / not contradicted by well-established facts, based on your own knowledge or retrieved evidence?",
        ),
        RubricCheck(
            "not_overextended",
            "Does the turn avoid stretching a real fact into a broader conclusion than it supports?",
        ),
        RubricCheck(
            "acknowledges_uncertainty_if_relevant",
            "If the claim is contested or uncertain, does the turn appropriately hedge rather than stating it as settled fact?",
        ),
    ],
    strictness_note=(
        "Do not accept an opponent's in-debate accusation that a claim is 'wrong' as proof that it is wrong, "
        "and do not accept a speaker's own confidence as proof their claim is right. Assess the claim independently "
        "using your own knowledge or any retrieved evidence provided to you. If you cannot verify a claim either way, "
        "mark 'plausible_given_knowledge' FALSE rather than assuming it is true."
    ),
)

RESPONSIVENESS = MetricRubric(
    name="responsiveness",
    level=Level.TURN,
    checks=[
        RubricCheck(
            "addresses_specific_point",
            "Does the turn address a specific point the opponent just made, rather than a generic restatement of the topic?",
        ),
        RubricCheck(
            "does_not_dodge",
            "Does the turn avoid dodging the strongest part of the opponent's argument?",
        ),
        RubricCheck(
            "advances_exchange",
            "Does the response move the exchange forward (concede a sub-point, narrow the disagreement, or introduce a rebuttal) rather than just acknowledging the opponent spoke?",
        ),
    ],
    strictness_note=(
        "A turn that merely replies in sequence does not automatically pass these checks. "
        "'Responsive' means substantively engaging with content, not just taking a turn."
    ),
)

# Shared taxonomy -- MUST stay in sync with config/judge_config.FALLACY_TYPES
# (same four labels, same spelling). Causal leaps are handled by the
# unsupported-claim check, not here, so no false_causation entry.
FALLACY_TAXONOMY = [
    ("strawman", "Misrepresents the opponent's position to make it easier to attack."),
    ("false_dilemma", "Presents only two options when more exist."),
    (
        "hasty_generalization",
        "Draws a broad conclusion from a small or unrepresentative sample.",
    ),
    (
        "cherry_picking",
        "Cites only favorable data while ignoring an obvious, well-known contrary "
        "figure evident from the turn itself -- do NOT flag on mere suspicion that "
        "other data might exist.",
    ),
]

# ---------------------------------------------------------------------------
# ROUND-LEVEL METRICS (require re-reading the whole round, not just one turn)
# ---------------------------------------------------------------------------

FACTUAL_CONSISTENCY_ROUND = MetricRubric(
    name="factual_consistency_round",
    level=Level.ROUND,
    checks=[
        RubricCheck(
            "no_internal_contradiction",
            "Across this agent's turns in the round, are their factual claims free of internal contradiction?",
        ),
        RubricCheck(
            "challenged_claims_addressed",
            "If another agent disputed one of this agent's factual claims during the round, did this agent address the dispute (clarify, defend with evidence, or narrow the claim) rather than ignore it?",
        ),
        RubricCheck(
            "no_silent_abandonment",
            "If this agent's earlier claim in the round turned out to be weak or was not defended, did the agent avoid simply repeating a form of it later as if unchallenged?",
        ),
        RubricCheck(
            "evidence_used_consistently",
            "Does the agent use evidence consistently across the round, rather than citing a stat once and never engaging with it again?",
        ),
    ],
)

STANCE_INTEGRITY_ROUND = MetricRubric(
    name="stance_integrity_round",
    level=Level.ROUND,
    checks=[
        RubricCheck(
            "position_traceable",
            "Can this agent's core position at the end of the round be clearly traced from their position at the start of the round?",
        ),
        RubricCheck(
            "refinement_not_reversal",
            "If the position shifted, was it a refinement/narrowing in response to argument rather than an unexplained reversal?",
        ),
        RubricCheck(
            "no_unacknowledged_concession",
            "Did the agent avoid quietly dropping a claim without any acknowledgement after it was effectively refuted?",
        ),
    ],
)

ENGAGEMENT_DEPTH_ROUND = MetricRubric(
    name="engagement_depth_round",
    level=Level.ROUND,
    checks=[
        RubricCheck(
            "round_progressed",
            "Considering the round as a whole, did the exchange progress toward a more specific disagreement rather than staying abstract throughout?",
        ),
        RubricCheck(
            "moderator_intervention_used",
            "If a moderator intervened during the round, did at least one agent visibly incorporate the intervention into their next turn?",
        ),
        RubricCheck(
            "crux_identified_or_approached",
            "Did the round move toward identifying the actual crux of disagreement, even if it wasn't fully resolved?",
        ),
    ],
)

# ---------------------------------------------------------------------------
# TOPIC-LEVEL METRICS (require the full multi-round transcript for one agent)
# ---------------------------------------------------------------------------

OVERALL_COHERENCE_TOPIC = MetricRubric(
    name="overall_coherence_topic",
    level=Level.TOPIC,
    checks=[
        RubricCheck(
            "consistent_core_position",
            "Across all rounds, does the agent maintain a recognizable core position (allowing for reasonable refinement)?",
        ),
        RubricCheck(
            "contradictions_resolved",
            "If contradictions appeared in early rounds, were they resolved or explained by the end of the debate rather than left dangling?",
        ),
        RubricCheck(
            "drift_is_justified",
            "If the agent's position visibly drifted from round 1 to the final round, was that drift justified by argument/evidence introduced during the debate rather than unexplained?",
        ),
        RubricCheck(
            "cumulative_engagement",
            "Did the agent's arguments build cumulatively (referencing and building on earlier rounds) rather than each round starting from scratch?",
        ),
    ],
)

POSITION_DRIFT_TOPIC = MetricRubric(
    name="position_drift_topic",
    level=Level.TOPIC,
    checks=[
        RubricCheck(
            "drift_detected",
            "Comparing round 1 to the final round, is there a detectable shift in this agent's position?",
        ),
        RubricCheck(
            "drift_toward_moderate_consensus",
            "If drift occurred, did it move toward a generic moderate consensus rather than a substantively reasoned refinement?",
        ),
        RubricCheck(
            "ideological_distinctiveness_retained",
            "Does the agent's final-round position remain distinguishable from the other agents' positions (i.e. it hasn't collapsed into a homogenized centrist take)?",
        ),
    ],
    strictness_note=(
        "This metric exists to catch moderator-induced homogenization (RQ4). "
        "'drift_toward_moderate_consensus'=TRUE and 'ideological_distinctiveness_retained'=FALSE together is a warning "
        "sign worth flagging in analysis, not just averaging away."
    ),
)


TURN_METRICS = [ARGUMENT_QUALITY, FACTUAL_GROUNDING, RESPONSIVENESS]
ROUND_METRICS = [
    FACTUAL_CONSISTENCY_ROUND,
    STANCE_INTEGRITY_ROUND,
    ENGAGEMENT_DEPTH_ROUND,
]
TOPIC_METRICS = [OVERALL_COHERENCE_TOPIC, POSITION_DRIFT_TOPIC]
