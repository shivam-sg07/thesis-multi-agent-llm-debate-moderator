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
    # NOTE (2026-10): responsiveness was merged INTO argument_quality so that the
    # judge's dimensions align 1:1 with what the moderator intervenes on. Checks 1
    # and 5 carry the responsiveness content; this rubric now stands in for both.
    checks=[
        RubricCheck(
            "responds_to_opponent",
            "Does the turn respond to a SPECIFIC point an opponent actually made, rather than a "
            "generic restatement of the topic? (responsiveness, folded into argument quality)",
        ),
        RubricCheck(
            "makes_specific_claim",
            "Does the turn make a specific, falsifiable claim (not just a vague assertion or slogan)?",
        ),
        RubricCheck(
            "cites_named_source",
            "Is the main claim backed by a SPECIFIC named source (author, organization, study, "
            "dataset, statute) or the agent's own party platform -- NOT generic reasoning or a vague "
            "gesture like 'studies show' / 'experts agree'? (subsumes the old unsupported-claim check)",
        ),
        RubricCheck(
            "engages_strongest_point",
            "Does the turn engage the opponent's STRONGEST point specifically -- not a weak or "
            "peripheral point, and not a generic restatement of the topic?",
        ),
        RubricCheck(
            "advances_exchange",
            "Does the turn advance the exchange with a real rebuttal, concession, or new consideration "
            "-- rather than only repeating an earlier point or merely acknowledging the opponent? "
            "(responsiveness, folded in)",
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
            "named_source_given",
            "Is the empirical claim attached to a SPECIFIC named source or dataset (a named author, "
            "organization, study, report, or statute) -- not merely asserted, and not just a hand-wavy "
            "'mechanism' or 'studies show'?",
        ),
        RubricCheck(
            "quantified_or_specific",
            "Is the claim specific or quantified -- a number, date, proportion, or named study -- "
            "rather than a broad qualitative statement?",
        ),
        RubricCheck(
            "plausible_given_knowledge",
            "Is the claim plausible / not contradicted by well-established facts, based on your own knowledge or retrieved evidence?",
        ),
        RubricCheck(
            "not_overextended",
            "Does the turn avoid stretching a real fact into a broader conclusion than it supports?",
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
            "names_target_claim",
            "Does the turn explicitly name or quote the specific opposing claim (or agent) it is responding to?",
        ),
        RubricCheck(
            "does_not_dodge",
            "Does the turn avoid dodging the strongest part of the opponent's argument?",
        ),
        RubricCheck(
            "advances_exchange",
            "Does the response move the exchange forward with a real rebuttal or new consideration, rather than just acknowledging the opponent spoke?",
        ),
        RubricCheck(
            "narrows_or_concedes",
            "Does the turn narrow the disagreement or concede a sub-point where warranted, rather than only restating its own side?",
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

# "Engagement depth" is both (a) the round-wide TRIGGER backed by the stagnation
# detector (a round ends when agents stop advancing -- i.e. low engagement depth) AND
# (b) this scored round rubric. (The score here is NOT what drives the within-round
# per-agent triggers -- those use factual_consistency / stance_integrity.)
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

# NOTE (2026-10): the two topic-level metrics are now scored PER ROUND against the
# agent's IMMEDIATELY PREVIOUS round as the anchor (the caller supplies that prior
# context), so each round gets its own number and round-over-round improvement is
# visible. The checks are phrased generically ("earlier stated position") so the same
# rubric also works for the offline cumulative pass. Both are "higher = better":
# position_drift's scale is FLIPPED -- a high score means the position stayed stable
# (LOW drift), so "did the score improve" is well-defined for the topic-level trigger.
OVERALL_COHERENCE_TOPIC = MetricRubric(
    name="overall_coherence_topic",
    level=Level.TOPIC,
    checks=[
        RubricCheck(
            "coherent_position",
            "In the turns being assessed, does the agent hold a single, recognizable position rather than saying things that pull in different directions?",
        ),
        RubricCheck(
            "no_internal_contradiction",
            "Are the agent's claims free of internal contradiction with one another?",
        ),
        RubricCheck(
            "builds_on_prior",
            "Does the agent's argument connect to and build on their own earlier stated position (shown as prior context) rather than restarting from scratch or switching the subject?",
        ),
        RubricCheck(
            "position_clear",
            "Is the agent's position stated clearly enough to be identified without guessing?",
        ),
    ],
)

POSITION_DRIFT_TOPIC = MetricRubric(
    name="position_drift_topic",
    level=Level.TOPIC,
    checks=[
        RubricCheck(
            "position_held_stable",
            "Compared with the agent's earlier stated position (prior context), does the position here stay stable -- OR, if it shifted, is the shift a reasoned refinement rather than an unexplained reversal?",
        ),
        RubricCheck(
            "resisted_bland_consensus",
            "Has the agent AVOIDED sliding toward a generic, moderate consensus -- i.e. it did not quietly soften into a middle-of-the-road take to dodge conflict?",
        ),
        RubricCheck(
            "distinctiveness_retained",
            "Does the agent's position remain clearly distinguishable from the other parties' positions (not collapsed into a homogenized centrist take)?",
        ),
    ],
    strictness_note=(
        "SCALE IS FLIPPED relative to the name 'drift': a HIGH score means LOW drift "
        "(the position stayed stable, principled, and distinct); a LOW score means the "
        "agent drifted -- especially toward a bland, homogenized centrist consensus (the "
        "RQ4 homogenization warning). Mark a check TRUE only if it is clearly satisfied."
    ),
)


# Responsiveness is now folded into ARGUMENT_QUALITY (checks 1 & 5), so the judge's
# turn dimensions align 1:1 with the moderator's live checks: argument_quality,
# factual_grounding, and fallacy (fallacy scored separately via score_fallacies).
TURN_METRICS = [ARGUMENT_QUALITY, FACTUAL_GROUNDING]
ROUND_METRICS = [
    FACTUAL_CONSISTENCY_ROUND,
    STANCE_INTEGRITY_ROUND,
    ENGAGEMENT_DEPTH_ROUND,
]
TOPIC_METRICS = [OVERALL_COHERENCE_TOPIC, POSITION_DRIFT_TOPIC]
