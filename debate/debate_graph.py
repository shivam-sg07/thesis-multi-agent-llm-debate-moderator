import random
import re

from langgraph.graph import StateGraph, END
import openai

from agents.democratic_agent import DemocraticAgent
from agents.republican_agent import RepublicanAgent
from agents.libertarian_agent import LibertarianAgent
from agents.green_agent import GreenAgent
from agents.constitution_agent import ConstitutionAgent
from agents.moderator_agent import ModeratorAgent
from debate.debate_state import DebateState
from rag.retrieve import retrieve_for_agent, retrieve_for_moderator

AGENT_ORDER = ["Republican", "Democratic", "Libertarian", "Green", "Constitution"]

agents = {
    "Republican": RepublicanAgent(),
    "Democratic": DemocraticAgent(),
    "Libertarian": LibertarianAgent(),
    "Green": GreenAgent(),
    "Constitution": ConstitutionAgent(),
}

STANCE_KEY = {
    "Republican": "republican_stance",
    "Democratic": "democratic_stance",
    "Libertarian": "libertarian_stance",
    "Green": "green_stance",
    "Constitution": "constitution_stance",
}

# Your Qdrant chunks use lowercase party_id values (see ingest log: party_id=republican, etc.)
# while AGENT_ORDER/agents use capitalized display names -- this is the bridge between them.
PARTY_ID = {
    "Republican": "republican",
    "Democratic": "democratic",
    "Libertarian": "libertarian",
    "Green": "green",
    "Constitution": "constitution",
}


# Name/label variants each agent might be addressed by in another agent's
# generated text. Kept simple (no LLM call) -- just string matching.
AGENT_ALIASES = {
    "Republican": ["republican", "republicans", "the gop"],
    "Democratic": ["democratic", "democrat", "democrats"],
    "Libertarian": ["libertarian", "libertarians"],
    "Green": ["green agent", "the green", "green party", "greens"],
    "Constitution": ["constitution agent", "constitution party", "the constitution party", "constitutionalist"],
}

CHALLENGE_BONUS = 10.0  # dominates hunger/jitter whenever it applies -- being named should almost always win the next turn
JITTER_SCALE = (
    0.5  # small enough to only break ties, never override a real hunger/challenge gap
)

MIN_TURNS_PER_ROUND = 8  # Tmin (expose 3.2) -- round can never end before this, regardless of state
MAX_TURNS_PER_ROUND = (
    12  # Tmax (expose 3.2) -- fallback safeguard, should rarely be hit if stagnation detection works
)
STAGNATION_WINDOW = 4  # how many of the most recent debater turns the stagnation check looks at

# Baseline 2 (Static Prompt): a ONE-TIME rigor directive injected into every
# agent's prompt (opening + continue). Since baseline 2 has NO moderator, it is
# phrased as self-enforced. Baselines 1/3/4 do NOT get this block (1 = control,
# 3/4 = the moderator supplies the rigor), so each baseline isolates one
# mechanism. See agent_turn_node.
STATIC_RIGOR_DIRECTIVE = """
DEBATE PRINCIPLES (follow these yourself throughout -- no moderator will correct you):
- Argue logically and stay internally consistent from turn to turn.
- Directly engage your opponents' ACTUAL arguments; never attack a distorted version (no straw man).
- Support every factual or statistical claim with a NAMED source; never invent a number.
- Do not state correlation as causation, and do not present only two options when more exist.
"""

# Injected into every debater prompt (opening, continue, repair). Keeps the
# language accessible without dumbing the substance down -- readability only.
PLAIN_LANGUAGE_GUIDE = """
HOW TO WRITE IT -- keep the language plain and accessible:
- Write like a sharp person explaining their point to a smart friend, not like an
  academic paper or a think-tank memo. Semi-formal, natural, direct.
- Prefer short everyday words over jargon. If you must use a technical or policy
  term, add a few plain words saying what it means.
- Keep sentences short and clear; avoid long, clause-stacked sentences.
- This is about being READABLE, not simplistic or childish: keep every argument,
  number, source, and qualifier intact -- just say it in plainer English.
"""


def _active(state) -> list:
    """The agents actually participating in THIS debate. Defaults to the full
    AGENT_ORDER (the CLI/main.py behavior), but the web UI can pass a subset of
    2-5 agents via state['active_agents']. All turn-selection / round / self-
    assessment logic keys off this instead of the global AGENT_ORDER so a debate
    can run with fewer than five agents."""
    return state.get("active_agents") or AGENT_ORDER


def _round_should_end(state: DebateState) -> bool:
    """
    Round length is no longer a fixed len(AGENT_ORDER)-turn cliff. Instead:
      - never ends before MIN_TURNS_PER_ROUND
      - always ends at MAX_TURNS_PER_ROUND (safety net against runaway rounds)
      - never ends on a natural seam until every active agent has taken at least
        one fresh turn this round (round-wise fairness -- _all_active_spoke_fresh)
      - otherwise ends on the first turn where nobody has an unresolved callout
        (state["challenged"] is all False) -- i.e. a natural seam, not mid-exchange
    Uses only state already being tracked -- no new API calls.

    Counts only FRESH DEBATER turns -- moderator flag turns (baseline 3) and repair
    turns (DEFEND/REVISE/RETRACT) are excluded, so round length measures genuine
    arguments the same way across baselines.
    """
    n = sum(
        1
        for t in state["turns_in_current_round"]
        if t["agent_name"] in _active(state) and not t.get("is_repair")
    )
    if n >= MAX_TURNS_PER_ROUND:
        return True  # unconditional hard cap
    if n < MIN_TURNS_PER_ROUND:
        return False
    # Round-wise fairness: don't end on a natural seam until every active agent
    # has had at least one fresh turn this round.
    if not _all_active_spoke_fresh(state):
        return False
    return not any(state["challenged"].values())


def _ensure_orchestration_state(state: DebateState) -> None:
    """Initializes turns_since_spoke / challenged / speaker_history the first time
    this state is seen, so the debate-runner that builds the initial DebateState
    doesn't need to know about these new fields."""
    if "turns_since_spoke" not in state or not state["turns_since_spoke"]:
        state["turns_since_spoke"] = {name: 0 for name in _active(state)}
    if "challenged" not in state or state["challenged"] is None:
        state["challenged"] = {name: False for name in _active(state)}
    if "speaker_history" not in state or state["speaker_history"] is None:
        state["speaker_history"] = []
    if "agent_feedback" not in state or state["agent_feedback"] is None:
        state["agent_feedback"] = {}

    # Baseline drives moderator behavior (1=none, 2=static prompt, 3=error-checker,
    # 4=full mediator). use_moderator is derived so all downstream checks keep working.
    if not state.get("baseline"):
        state["baseline"] = 4 if state.get("use_moderator", True) else 1
    state["use_moderator"] = state["baseline"] in (3, 4)

    if state.get("use_moderator", False):
        if state.get("moderator") is None:
            state["moderator"] = ModeratorAgent()
        if not state.get("stagnation_level"):
            state["stagnation_level"] = 0
        if not state.get("debater_turns_this_round"):
            state["debater_turns_this_round"] = 0
        if "pending_critique" not in state:
            state["pending_critique"] = None
        if "agent_self_assessments" not in state or state["agent_self_assessments"] is None:
            state["agent_self_assessments"] = {}


def _detect_challenges(state: DebateState, speaker: str, content: str) -> None:
    """After a turn is generated, checks its text for mentions of other agents'
    names/labels and marks them as challenged -- cheap string matching, no API call.
    Since agents are no longer forced to engage with any specific prior speaker
    (see prompt_builder), every mention here is a genuine, uncoerced choice by the
    model -- unlike the earlier version of this prompt, there's no mandatory
    mention to exclude."""
    lowered = content.lower()
    for agent_name, aliases in AGENT_ALIASES.items():
        if agent_name == speaker:
            continue
        if any(alias in lowered for alias in aliases):
            state["challenged"][agent_name] = True


def _select_next_agent(state: DebateState) -> str:
    """
    Picks who speaks next based on:
      - challenged: strong boost if they were just named/addressed *voluntarily*
        (not counting the mandatory "respond to X" mention)
      - hunger (turns_since_spoke): rises each turn they stay silent, so no one
        gets buried for the whole debate
      - cooldown: whoever just spoke is excluded outright, even if their score
        would otherwise win
      - jitter: small random tiebreaker so identical states don't always resolve
        the same way across the 10 independent runs per topic
      - circuit breaker: if the last 4 turns were entirely a back-and-forth
        between only 2 agents, both are excluded this turn regardless of score,
        forcing one of the other agents in. Safety net on top of the challenge
        fix above, in case a genuine (voluntary) mutual back-and-forth still locks up.
    No LLM call -- pure arithmetic over state already being tracked.
    """
    last_speaker = state.get("last_agent")
    order = _active(state)
    candidates = [a for a in order if a != last_speaker] or list(order)

    history = state.get("speaker_history", [])
    if len(history) >= 4 and len(set(history[-4:])) <= 2:
        locked_pair = set(history[-4:])
        diversified = [a for a in candidates if a not in locked_pair]
        if diversified:  # only apply if it doesn't empty the pool
            candidates = diversified

    def score(agent_name: str) -> float:
        challenge_score = (
            CHALLENGE_BONUS if state["challenged"].get(agent_name) else 0.0
        )
        hunger_score = state["turns_since_spoke"].get(agent_name, 0)
        jitter = random.uniform(0, JITTER_SCALE)
        return challenge_score + hunger_score + jitter

    return max(candidates, key=score)


def _all_active_spoke_fresh(state: DebateState) -> bool:
    """Round-wise fairness guarantee: True only once every active agent has taken
    at least one FRESH (non-repair) turn in the current round. Repair turns and
    the moderator's own turns don't count -- a round can't turn over while any
    party still hasn't had a genuine chance to speak this round."""
    active = set(_active(state))
    spoke_fresh = {
        t["agent_name"]
        for t in state["turns_in_current_round"]
        if not t.get("is_repair") and t["agent_name"] in active
    }
    return active.issubset(spoke_fresh)


def _round_context_text(state: DebateState) -> str:
    """All turns (debater + moderator) in the current round so far, for
    stagnation/summary prompts that need the whole round, not just recent turns."""
    lines = [
        f"[{t['agent_name']}]: {t['content']}" for t in state["turns_in_current_round"]
    ]
    return "\n\n".join(lines)


def _recent_debater_turns_text(state: DebateState, window: int) -> str:
    """The last `window` DEBATER turns this round (moderator's own turns excluded --
    stagnation is a property of the debaters, not the moderator's interjections)."""
    debater_turns = [
        t for t in state["turns_in_current_round"] if t["agent_name"] in _active(state)
    ]
    recent = debater_turns[-window:]
    lines = [f"[{t['agent_name']}]: {t['content']}" for t in recent]
    return "\n\n".join(lines)


def _append_moderator_turn(state: DebateState, text: str, rag_chunks: list = None) -> None:
    total_turns_so_far = sum(len(r["turns"]) for r in state["all_rounds"]) + len(
        state["turns_in_current_round"]
    )
    turn = {
        "agent_name": "Moderator",
        "content": text,
        "turn_number": total_turns_so_far + 1,
        "rag_query": None,
        "rag_chunks": rag_chunks or [],
    }
    state["turns_in_current_round"].append(turn)
    # Reuse the existing callout mechanism: if the moderator names a specific
    # agent, that agent should get priority to speak next (natural continuation).
    _detect_challenges(state, "Moderator", text)
    print(f"🎙️  Moderator:\n{text}\n")


def _close_round(state: DebateState) -> None:
    """Moves the current round's turns into all_rounds, advances current_round,
    and resets the round-scoped moderator counters."""
    state["all_rounds"].append(
        {
            "round_number": state["current_round"],
            "turns": state["turns_in_current_round"],
        }
    )
    state["turns_in_current_round"] = []
    state["current_round"] += 1
    if state.get("use_moderator", False):
        state["stagnation_level"] = 0
        state["debater_turns_this_round"] = 0
        state["pending_critique"] = None  # an outstanding critique never carries across rounds


def _agent_turns_text(state: DebateState, agent_name: str, this_round_only: bool) -> str:
    """This agent's own turns, either just the round that's about to close
    (this_round_only=True -- used for stance_integrity_round, which is
    inherently a single-round metric) or across the whole debate so far
    (this_round_only=False -- used for overall_coherence_topic/
    position_drift_topic, which want the full multi-round arc once
    MAX_ROUNDS > 1; under the current single-round protocol these two modes
    return the same turns)."""
    if this_round_only:
        turns = [t for t in state["turns_in_current_round"] if t["agent_name"] == agent_name]
    else:
        turns = []
        for round_obj in state["all_rounds"]:
            turns.extend(t for t in round_obj["turns"] if t["agent_name"] == agent_name)
        turns.extend(t for t in state["turns_in_current_round"] if t["agent_name"] == agent_name)
    lines = [f"[Turn {t['turn_number']}]: {t['content']}" for t in turns]
    return "\n\n".join(lines)


# Order (and inclusion) of the per-agent self-assessment metrics shown at each
# round close: three round-level then two topic-level.
_SELF_ASSESS_METRICS = (
    "factual_consistency_round",
    "stance_integrity_round",
    "engagement_depth_round",
    "overall_coherence_topic",
    "position_drift_topic",
)


def _format_self_assessment(agent_name: str, assessment: dict) -> str:
    parts = []
    for metric in _SELF_ASSESS_METRICS:
        if metric not in assessment:
            continue
        label = metric.replace("_round", "").replace("_topic", "").replace("_", " ")
        parts.append(f"{label} {assessment[metric]['score']}/5")
    return f"**{agent_name}** -- " + "; ".join(parts)


def _run_self_assessments(state: DebateState) -> None:
    """Live moderator self-assessment (not a trigger/intervention -- a passive
    scoring pass), run once per debater at every round close. Reuses the exact
    rubric checks the post-hoc evaluation script uses for stance_integrity_round/
    overall_coherence_topic/position_drift_topic (see ModeratorAgent.evaluate_round_and_topic)
    so the live and offline numbers stay comparable."""
    moderator = state["moderator"]
    round_num = state["current_round"]

    assessments = {}
    lines = []
    for agent_name in _active(state):
        round_text = _agent_turns_text(state, agent_name, this_round_only=True)
        if not round_text:
            continue  # agent never spoke this round
        full_text = _agent_turns_text(state, agent_name, this_round_only=False)
        result = moderator.evaluate_round_and_topic(agent_name, round_text, full_text)
        assessments[agent_name] = result
        lines.append(_format_self_assessment(agent_name, result))

    if not assessments:
        return
    state["agent_self_assessments"][round_num] = assessments
    text = (
        f"**Round {round_num} Self-Assessment** (moderator scores, each 0-5 -- "
        "round-level: factual consistency / stance integrity / engagement depth; "
        "topic-level: overall coherence / position drift):\n" + "\n".join(lines)
    )
    _append_moderator_turn(state, text)


def _finish_round(state: DebateState, reason: str, is_last_round: bool) -> None:
    """Ends the current round and -- unless it was the last allowed round -- opens
    a fresh one. This is the heart of the multi-round protocol. A round ends on
    exactly two conditions, both handled here:

      - reason="stagnation": the stagnation trigger fired. Rather than escalating
        within the round (the old 3-level model), the moderator names the
        stagnation + its reasons and starts a new round instructing the agents to
        advance (ModeratorAgent.generate_stagnation_round_transition). This is the
        primary, intended way rounds turn over.
      - reason="tmax": the round hit MAX_TURNS_PER_ROUND (Tmax) WITHOUT ever
        stagnating -- a productive round that simply ran long. The moderator
        summarises what went well / could improve, then opens the next round
        (generate_tmax_round_transition).

    On the LAST allowed round (is_last_round) there is no next round to open, so
    the moderator instead gives a closing summary (generate_final_summary) and,
    once _close_round increments current_round past total_rounds, the router/loop
    ends the debate. Either way the per-agent live self-assessment runs before the
    round actually closes, exactly as before.

    When a NEW round is opened, the moderator's transition text is stored in
    state["round_directive"] so every agent in that round is shown -- and told to
    follow -- the moderator's instructions for the new round."""
    moderator = state["moderator"]
    round_num = state["current_round"]
    round_context = _round_context_text(state)

    if is_last_round:
        text = moderator.generate_final_summary(round_num, round_context, reason)
        _append_moderator_turn(state, text)
        state["round_directive"] = ""  # no new round -- drop any prior directive
    else:
        if reason == "stagnation":
            text = moderator.generate_stagnation_round_transition(
                round_num, round_num + 1, round_context
            )
        else:  # "tmax"
            text = moderator.generate_tmax_round_transition(
                round_num, round_num + 1, round_context
            )
        _append_moderator_turn(state, text)
        # Carry the moderator's directive into the new round's agent prompts.
        state["round_directive"] = text

    _run_self_assessments(state)
    _close_round(state)


def _diagnose_new_argument(state: DebateState, agent_name: str, response: str) -> None:
    """
    Fallacy Trigger + Unsupported Claim Trigger, run against a fresh argument
    (i.e. NOT a revision turn -- those go through _resolve_pending_critique
    instead). If either fires, opens a pending_critique that hard-gates the
    debate: per the epistemic-repair protocol, agent_name must DEFEND/REVISE/
    RETRACT before anyone -- including agent_name themselves -- may introduce
    a new argument.
    """
    moderator = state["moderator"]
    topic = state["topic"]
    round_num = state["current_round"]

    trend_chunks = []
    evidence_block = ""
    if state.get("use_rag", False):
        trend_chunks = retrieve_for_moderator(
            query=f"{topic}: {response[:200]}", topic=state["topic_slug"]
        )
        if trend_chunks:
            evidence_block = "\n".join(f"- {c['text']}" for c in trend_chunks)

    diagnosis = moderator.diagnose_turn(topic, agent_name, response, evidence_block)

    # Stamp the moderator's own diagnosis onto the debater turn that was just
    # generated (it's the last turn appended -- the moderator hasn't spoken yet).
    # This lets the UI show the SAME fallacy/unsupported-claim assessment the
    # moderator acted on, instead of a second, independent judge count that
    # disagrees with what the moderator box shows.
    if state["turns_in_current_round"] and state["turns_in_current_round"][-1]["agent_name"] == agent_name:
        state["turns_in_current_round"][-1]["diagnosis"] = {
            "fallacy": diagnosis["fallacy_type"] if diagnosis["fallacy_detected"] else None,
            "fallacy_detected": diagnosis["fallacy_detected"],
            "unsupported_claim_detected": diagnosis["unsupported_claim_detected"],
            "factual_error_detected": diagnosis.get("factual_error_detected", False),
            "factual_error": diagnosis.get("factual_error", ""),
        }

    flaws = _flaws_from_diagnosis(diagnosis)
    if flaws:
        _record_feedback(state, agent_name, diagnosis)  # remember the lesson for this agent's future turns
        guidance = moderator.generate_repair_guidance(
            round_num, agent_name, flaws, evidence_block=evidence_block
        )
        _append_moderator_turn(state, guidance, rag_chunks=trend_chunks)
        state["pending_critique"] = {
            "agent_name": agent_name,
            "flaws": flaws,
            "guidance_history": [guidance],
        }


# Generalizable "lessons" per flaw type -- what the agent should learn from the
# moderator's critique, phrased as a forward-looking rule so it stops repeating
# the same CLASS of error (not just the specific instance).
_FALLACY_LESSONS = {
    "strawman": "Represent opponents' actual positions accurately before rebutting -- never attack a distorted version.",
    "false_dilemma": "Do not present only two options as if no others exist -- acknowledge plausible alternatives, then argue yours is best.",
    "hasty_generalization": "Do not generalize from one or a few cases -- scope claims to what the evidence actually supports.",
    "cherry_picking": "Do not cite only the data that favors you -- acknowledge obvious contrary evidence and explain why your reading still holds.",
}
# Covers unsupported claims INCLUDING unsupported causal leaps (no longer a
# separate fallacy category -- see config/judge_config.FALLACY_TYPES).
_UNSUPPORTED_LESSON = (
    "Cite a specific, named source for every statistic, factual, or causal claim -- do not assert "
    "numbers or facts without attribution, and do not state correlation as causation "
    "('is associated with' unless you can cite actual causal evidence)."
)
_FACTUAL_LESSON = (
    "Double-check every number and factual statement against a reliable source before asserting it -- "
    "do not state figures or facts that are incorrect."
)
_MAX_FEEDBACK = 4  # keep only the most recent lessons so the prompt stays small


def _record_feedback(state: DebateState, agent_name: str, diagnosis: dict) -> None:
    """Append concise, de-duplicated lessons from this critique to the agent's
    feedback log, which is fed back into its future prompts (feedback-forward)."""
    lessons = state["agent_feedback"].setdefault(agent_name, [])
    new = []
    if diagnosis["fallacy_detected"]:
        ft = diagnosis.get("fallacy_type", "")
        new.append(_FALLACY_LESSONS.get(ft, f"Avoid the {ft} fallacy the moderator flagged."))
    if diagnosis["unsupported_claim_detected"]:
        new.append(_UNSUPPORTED_LESSON)
    if diagnosis.get("factual_error_detected"):
        new.append(_FACTUAL_LESSON)
    for lesson in new:
        if lesson in lessons:
            lessons.remove(lesson)  # move a repeated lesson to the end (most recent)
        lessons.append(lesson)
    if len(lessons) > _MAX_FEEDBACK:
        state["agent_feedback"][agent_name] = lessons[-_MAX_FEEDBACK:]


def _flaws_from_diagnosis(diagnosis: dict) -> list:
    """Converts a diagnose_turn result (at most one fallacy + one unsupported
    claim) into a list of independent, individually-tracked flaw dicts. Each
    flaw carries its own revision_count and status so the agent can DEFEND/
    REVISE/RETRACT each one separately (epistemic-repair protocol: two flaws on
    one turn are resolved independently, not bundled into a single verdict)."""
    flaws = []
    if diagnosis["fallacy_detected"]:
        flaws.append({
            "kind": "fallacy",
            "label": diagnosis["fallacy_type"],
            "detail": diagnosis["fallacy_explanation"],
            "revision_count": 0,
            "status": "open",  # open -> resolved | unresolved
        })
    if diagnosis["unsupported_claim_detected"]:
        flaws.append({
            "kind": "unsupported_claim",
            "label": "unsupported claim",
            "detail": diagnosis["unsupported_claim"],
            "revision_count": 0,
            "status": "open",
        })
    if diagnosis.get("factual_error_detected"):
        flaws.append({
            "kind": "factual_error",
            "label": "factual error",
            "detail": diagnosis.get("factual_error", ""),
            "revision_count": 0,
            "status": "open",
        })
    return flaws


def _retrieve_moderator_evidence(state: DebateState, response: str) -> tuple[list, str]:
    """Re-retrieves shared trend evidence for a specific piece of text (a
    DEFEND/REVISE response, in this case) -- same retrieval this agent's
    original flagged turn got, but re-checked fresh against the NEW text
    rather than reusing the now-stale evidence_block from the original
    diagnosis. Returns ([], "") when RAG is off, same as the initial diagnosis path."""
    if not state.get("use_rag", False):
        return [], ""
    topic = state["topic"]
    chunks = retrieve_for_moderator(query=f"{topic}: {response[:200]}", topic=state["topic_slug"])
    evidence_block = "\n".join(f"- {c['text']}" for c in chunks) if chunks else ""
    return chunks, evidence_block


def _resolve_pending_critique(state: DebateState, agent_name: str, response: str) -> None:
    """
    Evaluates a forced resolution turn against EACH still-open issue
    independently (per-issue revision budget: max 2 attempts). The agent may
    have chosen a different DEFEND/REVISE/RETRACT per issue; each is judged and
    advanced on its own. state["pending_critique"] is cleared only once every
    issue has closed (resolved or budget-exhausted-and-marked-unresolved) --
    only then can _select_next_agent run and a new argument be introduced.

    On a clean resolution there is NO moderator acknowledgement turn: the next
    participant simply responds to the agent's now-accepted position (the
    revision text itself is already in the transcript). Only substantive
    notices remain -- a per-issue "unresolved" notice when an issue exhausts
    its budget, and follow-up repair guidance for issues still open.

    Re-checks RAG against THIS response so DEFEND/REVISE is judged against what
    the shared reference data currently supports, not stale evidence.
    """
    moderator = state["moderator"]
    round_num = state["current_round"]
    critique = state["pending_critique"]

    open_flaws = [f for f in critique["flaws"] if f["status"] == "open"]

    trend_chunks, evidence_block = _retrieve_moderator_evidence(state, response)

    verdicts = moderator.evaluate_revision(
        agent_name, open_flaws, response, evidence_block=evidence_block
    )

    # Advance each open issue independently.
    for flaw, verdict in zip(open_flaws, verdicts):
        if verdict["resolved"]:
            flaw["status"] = "resolved"
        else:
            flaw["revision_count"] += 1
            if flaw["revision_count"] >= 2:
                flaw["status"] = "unresolved"
                flaw["final_feedback"] = verdict["feedback"]
            # else: stays open for one more forced attempt

    # Substantive notice for any issue that just exhausted its budget (this
    # stays in the transcript -- unlike the removed resolution acknowledgement).
    for flaw in critique["flaws"]:
        if flaw["status"] == "unresolved" and not flaw.get("notified"):
            notice = moderator.generate_unresolved_notice(
                round_num, agent_name, flaw["detail"], flaw.get("final_feedback", "")
            )
            _append_moderator_turn(state, notice, rag_chunks=trend_chunks)
            flaw["notified"] = True

    still_open = [f for f in critique["flaws"] if f["status"] == "open"]
    if still_open:
        # Same agent is forced again for the remaining issue(s). No "final
        # attempt" wording is surfaced (is_followup only re-explains and re-asks).
        guidance = moderator.generate_repair_guidance(
            round_num, agent_name, still_open, evidence_block=evidence_block, is_followup=True
        )
        _append_moderator_turn(state, guidance, rag_chunks=trend_chunks)
        critique["guidance_history"].append(guidance)
    else:
        # Every issue closed (resolved or unresolved). Open the floor with no
        # acknowledgement turn -- the next agent responds directly.
        state["pending_critique"] = None


def _build_errorcheck_flag(agent_name: str, result: dict) -> str:
    """Baseline 3's STANDARD fact-check flag. Reports the detected factual error
    only -- it does not explain how to repair, summarise, or tailor to context
    (that is what separates the fact-checker from the full mediator)."""
    fe = result.get("factual_error", "")
    why = result.get("factual_error_explanation", "")
    detail = f"\"{fe}\"" + (f" -- {why}" if why else "")
    return (
        f"FACT-CHECK NOTICE for {agent_name} -- a factual error was detected:\n"
        f"  {detail}\n"
        "This is a flag only. Please correct it in your next turn."
    )


def _run_error_checker(state: DebateState, agent_name: str, response: str) -> None:
    """Baseline 3 (pure FACT-CHECKER): checks ONLY factual accuracy -- flags a
    statement that is actually false (whether or not it is cited). It does NOT
    check fallacies or sourcing, and it does NOT gate the debate, summarise, or
    feed lessons forward -- it just reports a factual error, then the debate
    continues normally."""
    moderator = state["moderator"]
    topic = state["topic"]
    round_num = state["current_round"]

    trend_chunks = []
    evidence_block = ""
    if state.get("use_rag", False):
        trend_chunks = retrieve_for_moderator(
            query=f"{topic}: {response[:200]}", topic=state["topic_slug"]
        )
        if trend_chunks:
            evidence_block = "\n".join(f"- {c['text']}" for c in trend_chunks)

    result = moderator.factcheck_turn(topic, agent_name, response, evidence_block)

    # Stamp ONLY the factual-error result onto the debater turn -- baseline 3 does
    # not check fallacy/unsupported, so the UI shows only the fact-check readout.
    if state["turns_in_current_round"] and state["turns_in_current_round"][-1]["agent_name"] == agent_name:
        state["turns_in_current_round"][-1]["diagnosis"] = {
            "factual_error_detected": result["factual_error_detected"],
            "factual_error": result.get("factual_error", ""),
        }

    if result["factual_error_detected"]:
        msg = _build_errorcheck_flag(agent_name, result)
        moderator._log(round_num, ["factual_error"], target_agent=agent_name, text=msg)
        _append_moderator_turn(state, msg, rag_chunks=trend_chunks)


def _run_moderator(state: DebateState, agent_name: str, response: str) -> None:
    """
    Dispatches to the epistemic-repair flow (if this turn resolved an
    outstanding critique) or fresh-argument diagnosis (otherwise), then applies
    the round-turnover rules of the multi-round protocol.

    A round ends -- and, unless it was the last allowed round, a new one begins --
    on either the stagnation trigger or the Tmax safeguard (see _finish_round).
    Both are only evaluated once (a) nothing is currently gating the debate (a
    revision cycle in progress is not stagnation, and we never end a round
    mid-repair) and (b) the round has reached its Tmin floor. Stagnation is
    checked first, so a round that stalls turns over immediately; Tmax is the
    fallback for a round that ran its full length without stalling.
    """
    if state.get("pending_critique"):
        _resolve_pending_critique(state, agent_name, response)
    else:
        _diagnose_new_argument(state, agent_name, response)

    moderator = state["moderator"]
    topic = state["topic"]

    # A critique opened by this turn's diagnosis must resolve before the round can
    # turn over -- don't stagnation-check or Tmax-close in the middle of a repair.
    if state.get("pending_critique") is not None:
        return

    # A round can never end before its Tmin floor (applies to BOTH triggers below;
    # Tmax >= Tmin, so this never blocks the safeguard itself).
    if state["debater_turns_this_round"] < MIN_TURNS_PER_ROUND:
        return

    # On the last allowed round there is no next round to open -- _finish_round
    # gives a closing summary instead of a transition.
    is_last_round = state["current_round"] >= state["total_rounds"]

    # --- Stagnation trigger: end this round and start a fresh one (primary path).
    # Coverage gate: never turn over on stagnation while some active agent still
    # hasn't taken a fresh turn this round -- otherwise a stall among the agents
    # who happened to speak first would silence the rest for the whole round.
    if _all_active_spoke_fresh(state):
        recent_text = _recent_debater_turns_text(state, STAGNATION_WINDOW)
        if moderator.detect_stagnation(topic, recent_text):
            _finish_round(state, reason="stagnation", is_last_round=is_last_round)
            return

    # --- Tmax safeguard: round ran its full length. Unconditional hard cap so a
    # round can never run forever, even if coverage were somehow still unmet.
    if state["debater_turns_this_round"] >= MAX_TURNS_PER_ROUND:
        _finish_round(state, reason="tmax", is_last_round=is_last_round)


def build_context_window(state: DebateState, turns_to_include: int = None) -> str:
    """Build context from all turns, or the most recent N turns if turns_to_include is set."""
    all_turns = []
    for round_obj in state["all_rounds"]:
        all_turns.extend(round_obj["turns"])
    all_turns.extend(state["turns_in_current_round"])

    if turns_to_include is not None:
        all_turns = all_turns[-turns_to_include:]

    lines = [f"[{t['agent_name']}]: {t['content']}" for t in all_turns]
    return "\n\n".join(lines)


def build_rag_query(state: DebateState, agent_name: str, is_opening: bool) -> str:
    """
    query = topic + agent's own stance (+ opponent's last statement when rebutting).
    Uses the display topic (state['topic']) since that's what's semantically meaningful
    for embedding -- topic_slug is only used for the metadata filter, not the query text.
    """
    topic = state["topic"]
    if is_opening:
        return f"{topic} policy position from a {agent_name} perspective"

    last_turn_content = ""
    if state["turns_in_current_round"]:
        last_turn_content = state["turns_in_current_round"][-1]["content"]
    elif state["all_rounds"]:
        last_turn_content = state["all_rounds"][-1]["turns"][-1]["content"]

    return (
        f"{topic} policy position from a {agent_name} perspective, "
        f"responding to: {last_turn_content[:200]}"
    )


def format_rag_context(chunks: list) -> str:
    """Render retrieved chunks as a clearly labeled block, kept separate from persona instructions."""
    if not chunks:
        return ""
    lines = [
        f"- ({c.get('party_id') or 'general'} / {c.get('topic') or 'general'}): {c['text']}"
        for c in chunks
    ]
    return (
        "BACKGROUND CONTEXT (retrieved reference material -- use as supporting "
        "evidence, do not treat this as your own words):\n" + "\n".join(lines)
    )


def invoke_with_adaptive_context(agent, state, prompt_builder):
    """
    Try invoking with full debate history first. If the model rejects the request
    for being too long, progressively drop the oldest turns and retry.
    No hardcoded context/turn limits — purely reactive to what the API actually rejects.
    """
    all_turns_count = sum(len(r["turns"]) for r in state["all_rounds"]) + len(
        state["turns_in_current_round"]
    )
    turns_to_include = all_turns_count  # start with everything, trim only if needed

    while True:
        context = build_context_window(state, turns_to_include)
        prompt = prompt_builder(context)
        try:
            return agent.invoke(prompt)
        except openai.BadRequestError as e:
            msg = str(e).lower()
            if "context" in msg and (
                "length" in msg or "window" in msg or "token" in msg
            ):
                if turns_to_include <= 1:
                    raise
                turns_to_include -= 1
                print(
                    f"⚠️ Context too long, retrying with last {turns_to_include} turns..."
                )
            else:
                raise


def agent_turn_node(state: DebateState) -> DebateState:
    _ensure_orchestration_state(state)

    # Epistemic-repair protocol: an outstanding critique hard-gates the debate --
    # nobody else may speak, and this agent's turn cannot introduce a new
    # argument, until it's resolved (see _resolve_pending_critique).
    pending_critique = state.get("pending_critique")
    if pending_critique:
        agent_name = pending_critique["agent_name"]
    else:
        agent_name = _select_next_agent(state)

    agent = agents[agent_name]
    use_rag = state.get("use_rag", False)
    print(
        f"⏳ Calling {agent_name} agent... (round {state['current_round']}/{state['total_rounds']})"
        f"{' [RAG]' if use_rag else ''}"
        f"{' [RESOLVING CRITIQUE]' if pending_critique else ''}"
    )

    is_very_first_turn = not state["debate_started"]
    last_speaker = state["last_agent"]
    topic = state["topic"]

    # Framed debate question (shown to every agent) and this agent's accumulated
    # moderator feedback (fed forward so it stops repeating the same errors).
    description = state.get("topic_description", "") or ""
    question_block = f"\nDEBATE QUESTION:\n{description}\n" if description else ""
    _fb = state.get("agent_feedback", {}).get(agent_name, [])
    feedback_block = (
        "\nMODERATOR FEEDBACK ON YOUR EARLIER TURNS -- actively AVOID repeating these mistakes:\n"
        + "\n".join(f"- {lesson}" for lesson in _fb) + "\n"
        if _fb else ""
    )

    # When a new round has been opened by the moderator (stagnation or Tmax
    # turnover), its transition text is stored as a directive every agent in the
    # new round must follow. Only applies from round 2 onward (round 1 has none).
    _directive = state.get("round_directive", "") or ""
    directive_block = (
        f"\nMODERATOR'S DIRECTIVE FOR THIS NEW ROUND (Round {state['current_round']}) -- "
        f"you MUST follow it:\n{_directive}\n"
        if _directive and state.get("current_round", 1) > 1 else ""
    )

    # Baseline 2 (Static Prompt): one-time self-enforced rigor directive; empty
    # for every other baseline (see STATIC_RIGOR_DIRECTIVE).
    rigor_block = STATIC_RIGOR_DIRECTIVE if state.get("baseline", 4) == 2 else ""

    # --- Retrieval (only if enabled) ---
    rag_query = None
    rag_chunks = []
    rag_block = ""
    if use_rag:
        rag_query = build_rag_query(state, agent_name, is_opening=is_very_first_turn)
        rag_chunks = retrieve_for_agent(
            query=rag_query,
            party_id=PARTY_ID[agent_name],
            topic=state["topic_slug"],
        )
        rag_block = format_rag_context(rag_chunks)

    if is_very_first_turn:

        def prompt_builder(_context):
            context_piece = f"\n{rag_block}\n" if rag_block else ""
            return f"""
Topic: {topic}
{question_block}{rigor_block}{context_piece}
Provide your opening position ON THIS DEBATE QUESTION with 2-3 key arguments and supporting evidence/reasoning.
Be specific and data-driven, and ground your claims in the reference material where relevant.
No generic pleasantries—dive straight into substance.
Respond in 80-120 words.
{PLAIN_LANGUAGE_GUIDE}
"""
    elif pending_critique:
        # Epistemic-repair protocol: this turn is dedicated entirely to
        # resolving the outstanding issue(s) -- no new argument allowed. Only
        # the still-OPEN issues are shown; any already resolved/unresolved this
        # cycle have dropped out.
        open_flaws = [f for f in pending_critique["flaws"] if f["status"] == "open"]
        problem_lines = []
        for i, f in enumerate(open_flaws, 1):
            if f["kind"] == "fallacy":
                problem_lines.append(
                    f"Issue {i} -- Logical fallacy ({f['label']}): {f['detail']}"
                )
            elif f["kind"] == "factual_error":
                problem_lines.append(
                    f"Issue {i} -- Factual error (a false/incorrect statement): \"{f['detail']}\""
                )
            else:
                problem_lines.append(
                    f"Issue {i} -- Unsupported claim: \"{f['detail']}\""
                )
        latest_guidance = pending_critique["guidance_history"][-1]
        multi = len(open_flaws) > 1

        def prompt_builder(context):
            return f"""
{context}

MODERATOR'S OUTSTANDING ISSUE(S) WITH YOUR LAST TURN:
{chr(10).join(problem_lines)}

MODERATOR'S GUIDANCE:
{latest_guidance}

You MUST resolve {"EACH issue above" if multi else "this issue"} before anything else.
For {"each issue, choose independently" if multi else "it, choose"} exactly ONE of these THREE
EQUALLY VALID options -- pick the one that is actually true of your claim, do NOT default to REVISE:
- DEFEND (choose this when your claim is correct and you can back it): stand by your
  ORIGINAL claim and supply the stronger evidence, source, or reasoning that supports it as stated.
  A well-supported DEFEND is fully accepted -- you do NOT have to weaken a claim you can prove.
- REVISE (only when the claim is partly right but overstated): narrow it to the defensible core.
- RETRACT (choose this when the claim genuinely cannot be supported): withdraw that specific claim.
  Retracting one unsupportable claim is honest and costs you nothing -- your overall position stands.
{"You may choose differently for different issues. Label each response with its issue number." if multi else ""}

Do NOT reflexively narrow or hedge every claim. If you are right, DEFEND and hold your ground;
if you are wrong, RETRACT cleanly. Keep your ideological position forceful and distinct throughout.

State your DEFEND / REVISE / RETRACT choice{"s" if multi else ""}, then do it.
Do NOT introduce any new argument in this turn -- only resolve the issue(s).
For any DEFEND or REVISE, respond with enough precision -- naming your source,
qualifying the claim -- staying within about 120 words total.
For a RETRACT, a short, direct withdrawal is enough -- do not pad it.
{PLAIN_LANGUAGE_GUIDE}
"""
    else:

        def prompt_builder(context):
            context_piece = f"\n{rag_block}\n" if rag_block else ""
            return f"""
{context}
{question_block}{directive_block}{rigor_block}{context_piece}{feedback_block}
{agent_name} Agent: Continue the debate on the question above.
- Engage with whichever prior argument you find most important to challenge or build on --
  this does not have to be the most recent turn; you may return to an earlier point if it's
  more relevant to rebut
- Respond to the opponent's latest ACCEPTED or REVISED position, not an earlier
  draft that was since revised, defended, retracted, or marked unresolved by the moderator
- Explicitly name the agent whose point you are addressing
- Do NOT repeat your previous arguments unless directly challenged
- Cite data, studies, or real-world examples -- ground claims in the reference material where relevant
- Respond in 80-120 words, using the extra length to properly hedge or source
  your claim rather than piling on more distinct claims
{PLAIN_LANGUAGE_GUIDE}
"""

    response = invoke_with_adaptive_context(agent, state, prompt_builder)
    print(f"✅ {agent_name} responded:\n{response}\n")

    total_turns_so_far = sum(len(r["turns"]) for r in state["all_rounds"]) + len(
        state["turns_in_current_round"]
    )
    turn = {
        "agent_name": agent_name,
        "content": response,
        "turn_number": total_turns_so_far + 1,
        # A repair turn (DEFEND/REVISE/RETRACT resolving an open critique) is not a
        # fresh contribution -- it neither counts toward the round's turn budget nor
        # satisfies the round-wise coverage gate. See _all_active_spoke_fresh.
        "is_repair": bool(pending_critique),
        "rag_query": rag_query,
        "rag_chunks": [
            {
                "party_id": c.get("party_id"),
                "topic": c.get("topic"),
                "source_type": c.get("source_type"),
                "text": c["text"],
            }
            for c in rag_chunks
        ],
    }
    state["turns_in_current_round"].append(turn)
    state["last_agent"] = agent_name
    state["debate_started"] = True
    state[STANCE_KEY[agent_name]] = response[:150]

    # --- update dynamic turn-selection state for the next call ---
    state["challenged"][agent_name] = (
        False  # this agent just got their turn, challenge consumed
    )
    for name in _active(state):
        state["turns_since_spoke"][name] = (
            0 if name == agent_name else state["turns_since_spoke"].get(name, 0) + 1
        )
    _detect_challenges(state, agent_name, response)
    state["speaker_history"].append(agent_name)

    # --- post-turn moderation, dispatched by baseline ---
    # Repair turns don't advance the round's turn budget -- only fresh arguments do.
    is_fresh = not turn["is_repair"]
    baseline = state.get("baseline", 4)
    if baseline == 4:  # Full LLM Mediator: diagnose + repair-gate + stagnation/summary
        if is_fresh:
            state["debater_turns_this_round"] += 1
        _run_moderator(state, agent_name, response)
    elif baseline == 3:  # Error-checker: detect + flag with a standard template, then continue
        if is_fresh:
            state["debater_turns_this_round"] += 1
        _run_error_checker(state, agent_name, response)
        if _round_should_end(state):
            _close_round(state)
    else:  # baselines 1 & 2: no moderator -- natural round seam only
        if _round_should_end(state):
            _close_round(state)

    return state


def round_router(state: DebateState) -> str:
    if state["current_round"] > state["total_rounds"]:
        return "end"
    return "continue"


def build_debate_graph(total_rounds: int):
    graph = StateGraph(DebateState)
    graph.add_node("agent_turn", agent_turn_node)
    graph.set_entry_point("agent_turn")
    graph.add_conditional_edges(
        "agent_turn",
        round_router,
        {"continue": "agent_turn", "end": END},
    )
    return graph.compile()
