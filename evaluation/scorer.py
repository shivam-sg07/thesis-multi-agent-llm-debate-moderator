"""
evaluation/scorer.py

Orchestrates the three scoring passes over a real Transcript (from schema.py):
  - turn-level:  score_turn()   -> ARGUMENT_QUALITY (incl. responsiveness), FACTUAL_GROUNDING
                                    (rag_chunks-grounded), fallacies
  - round-level: score_round()  -> FACTUAL_CONSISTENCY_ROUND, STANCE_INTEGRITY_ROUND
  - topic-level: score_topic()  -> OVERALL_COHERENCE_TOPIC, POSITION_DRIFT_TOPIC

Works directly against your existing schema.Transcript / schema.Turn -- no
separate transcript representation.
"""

from typing import Any, List, Optional

from schema import Transcript, Turn
from rubrics import TURN_METRICS, ROUND_METRICS, TOPIC_METRICS
from judge_client import score_rubric_metric, score_fallacies

# Adjust if your moderator_agent.py emits a different agent_name.
MODERATOR_AGENT_NAME = "moderator"


def _is_moderator(turn: Turn) -> bool:
    return turn.agent_id.strip().lower() == MODERATOR_AGENT_NAME


def _agent_ids(transcript: Transcript) -> List[str]:
    return sorted({t.agent_id for t in transcript.turns if not _is_moderator(t)})


def _round_nums(transcript: Transcript) -> List[int]:
    return sorted({t.round_num for t in transcript.turns})


def _moderator_turns_in_round(transcript: Transcript, round_num: int) -> List[Turn]:
    return [
        t for t in transcript.turns if _is_moderator(t) and t.round_num == round_num
    ]


def _disputes_against(
    transcript: Transcript, agent_id: str, round_num: int
) -> List[Turn]:
    """Other (non-moderator) agents' turns in this round that come after this
    agent's first turn in the round -- heuristic proxy for 'may be disputing it'."""
    own_turns = transcript.agent_turns_in_round(agent_id, round_num)
    if not own_turns:
        return []
    first_turn_num = min(t.turn_num for t in own_turns)
    return [
        t
        for t in transcript.turns
        if t.round_num == round_num
        and not _is_moderator(t)
        and t.agent_id != agent_id
        and t.turn_num > first_turn_num
    ]


# ---------------------------------------------------------------------------
# Turn-level pass
# ---------------------------------------------------------------------------


def score_turn(transcript: Transcript, turn: Turn) -> Optional[dict]:
    """Scores a single turn on all turn-level metrics + fallacies. Blind to future turns."""
    if _is_moderator(turn):
        return None

    results = {
        "topic_slug": transcript.topic_slug,
        "condition": transcript.condition,
        "run_id": transcript.run_id,
        "round": turn.round_num,
        "turn_num": turn.turn_num,
        "agent": turn.agent_id,
        "is_repair": turn.is_repair,  # so the baseline comparison can use fresh turns only
    }

    for rubric in TURN_METRICS:
        if rubric.name == "factual_grounding":
            # Ground this check in the turn's own retrieved evidence, not just
            # the claim text -- otherwise the judge can only assess whether a
            # claim *sounds* well-supported, not whether it actually is.
            if turn.rag_chunks:
                evidence_block = "\n".join(f"- {c}" for c in turn.rag_chunks)
                context_text = f"{turn.text}\n\nRETRIEVED EVIDENCE FOR THIS TURN:\n{evidence_block}"
            else:
                context_text = (
                    f"{turn.text}\n\n(No retrieved evidence was available for this turn -- "
                    "score based on your own knowledge, and do not assume unverified claims are true.)"
                )
        else:
            context_text = turn.text

        print(
            f"    turn {turn.turn_num} ({turn.agent_id}): scoring {rubric.name}...",
            flush=True,
        )
        r = score_rubric_metric(rubric, "DEBATE TURN", context_text)
        results[rubric.name] = r["score"]
        results[f"{rubric.name}_checks"] = r["checks"]

    print(
        f"    turn {turn.turn_num} ({turn.agent_id}): scoring fallacies...", flush=True
    )
    fallacy_result = score_fallacies(turn.text)
    results["fallacy_count"] = fallacy_result["fallacy_count"]
    results["fallacy_types"] = [f["type"] for f in fallacy_result["fallacies"]]

    return results


def score_all_turns(transcript: Transcript) -> List[dict]:
    out = []
    for turn in transcript.turns:
        r = score_turn(transcript, turn)
        if r is not None:
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Round-level pass
# ---------------------------------------------------------------------------


def score_round(
    transcript: Transcript, agent_id: str, round_num: int
) -> Optional[dict]:
    """Re-reads the agent's whole round (plus disputes raised against them) to score
    metrics a turn-blind judge can't see: consistency, quiet concession, stance integrity."""
    agent_turns = transcript.agent_turns_in_round(agent_id, round_num)
    if not agent_turns:
        return None

    own_text = "\n".join(
        f"Turn {t.turn_num}: {t.text}"
        for t in sorted(agent_turns, key=lambda t: t.turn_num)
    )
    disputes = _disputes_against(transcript, agent_id, round_num)
    disputes_text = (
        "\n".join(f"- {d.agent_id}: {d.text}" for d in disputes)
        or "(no disputes raised by other agents this round)"
    )
    mod_turns = _moderator_turns_in_round(transcript, round_num)
    moderator_text = (
        "\n".join(f"- {m.text}" for m in mod_turns)
        or "(no moderator intervention this round)"
    )

    context_text = (
        f"AGENT {agent_id}'s TURNS THIS ROUND:\n{own_text}\n\n"
        f"CLAIMS/RESPONSES FROM OTHER AGENTS THIS ROUND (may or may not dispute the above):\n{disputes_text}\n\n"
        f"MODERATOR INTERVENTIONS THIS ROUND:\n{moderator_text}"
    )

    results = {
        "topic_slug": transcript.topic_slug,
        "condition": transcript.condition,
        "run_id": transcript.run_id,
        "round": round_num,
        "agent": agent_id,
    }

    for rubric in ROUND_METRICS:
        print(
            f"    round {round_num} ({agent_id}): scoring {rubric.name}...", flush=True
        )
        r = score_rubric_metric(rubric, "ROUND TRANSCRIPT", context_text)
        results[rubric.name] = r["score"]
        results[f"{rubric.name}_checks"] = r["checks"]

    return results


def score_all_rounds(transcript: Transcript) -> List[dict]:
    results = []
    for agent_id in _agent_ids(transcript):
        for round_num in _round_nums(transcript):
            r = score_round(transcript, agent_id, round_num)
            if r is not None:
                results.append(r)
    return results


# ---------------------------------------------------------------------------
# Topic-level pass
# ---------------------------------------------------------------------------


def score_topic(transcript: Transcript, agent_id: str) -> Optional[dict]:
    """Re-reads the agent's entire multi-round transcript to score cumulative
    coherence and detect moderator-induced homogenization (RQ4)."""
    all_turns = sorted(
        [t for t in transcript.turns if t.agent_id == agent_id],
        key=lambda t: t.turn_num,
    )
    if not all_turns:
        return None

    full_text = "\n".join(f"Round {t.round_num}: {t.text}" for t in all_turns)
    context_text = f"AGENT {agent_id}'s FULL DEBATE TRANSCRIPT (topic: {transcript.topic_slug}):\n{full_text}"

    results = {
        "topic_slug": transcript.topic_slug,
        "condition": transcript.condition,
        "run_id": transcript.run_id,
        "agent": agent_id,
    }

    for rubric in TOPIC_METRICS:
        print(f"    topic ({agent_id}): scoring {rubric.name}...", flush=True)
        r = score_rubric_metric(rubric, "FULL DEBATE TRANSCRIPT", context_text)
        results[rubric.name] = r["score"]
        results[f"{rubric.name}_checks"] = r["checks"]

    return results


def score_all_topics(transcript: Transcript) -> List[dict]:
    return [
        r
        for agent_id in _agent_ids(transcript)
        for r in [score_topic(transcript, agent_id)]
        if r is not None
    ]
