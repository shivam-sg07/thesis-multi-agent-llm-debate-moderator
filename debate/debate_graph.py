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
from rag.retrieve import retrieve_for_agent, retrieve_for_moderator, retrieve_own_party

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

MIN_TURNS_PER_ROUND = 12  # Tmin (expose 3.2) -- round can never end before this (so each agent gets ~3 turns/round)
MAX_TURNS_PER_ROUND = (
    16  # Tmax (expose 3.2) -- fallback safeguard, should rarely be hit if stagnation detection works
)
STAGNATION_WINDOW = 4  # how many of the most recent debater turns the stagnation check looks at
STAGNATION_PERSISTENCE = 2  # consecutive stagnation detections required before a round ends on stagnation
                            # (loosens the trigger: one borderline "looks repetitive" check won't end the round)

# --- Round-level trigger (B4 only): a per-agent, WITHIN-round NOTICE (non-gating). ---
# Once an agent has taken >=ROUND_LEVEL_MIN_TURNS fresh turns in the CURRENT round, the
# moderator live-scores that agent's turns-so-far this round on factual_consistency and
# stance_integrity; if either is <= ROUND_LEVEL_TRIGGER_MAX it fires a round-level notice
# for that agent, and re-checks on each later turn that round. (Engagement depth is NOT a
# scored round dimension -- it is the round-wide stagnation trigger, renamed.)
ROUND_LEVEL_TRIGGER_MAX = 2.0   # a round-dimension score at/below this fires the trigger
ROUND_LEVEL_MIN_TURNS = 3       # fresh turns THIS round an agent needs before it's checked
_ROUND_LEVEL_DIMS = [
    ("factual_consistency_round", "factual consistency"),
    ("stance_integrity_round", "stance integrity"),
]

# --- Topic-level trigger (B4 only): a per-agent, CROSS-round NOTICE (non-gating). ---
# The two topic metrics (overall_coherence, position_drift -> "position stability",
# both higher = better) are scored PER ROUND at each round close and stored silently.
# Starting at round TOPIC_LEVEL_MIN_ROUND, once per agent per round, the moderator
# compares the two most recent COMPLETED rounds: if the agent's average topic score
# IMPROVED, no trigger; if it did not improve AND BOTH topic scores are
# <= TOPIC_LEVEL_TRIGGER_MAX, the trigger fires. On a fire the agent's check resets:
# it is scored-but-not-triggered until TOPIC_LEVEL_RESET_GAP rounds have elapsed since
# the fire (the same 2-round warm-up as the start). Scores are SHOWN only at debate end.
TOPIC_LEVEL_TRIGGER_MAX = 2.5   # both topic scores must be at/below this to fire
TOPIC_LEVEL_MIN_ROUND = 3       # first round the topic check can run (needs 2 prior rounds)
TOPIC_LEVEL_RESET_GAP = 3       # current_round - last-fire(or 0) must be >= this to be eligible
_TOPIC_LEVEL_DIMS = [
    ("overall_coherence_topic", "overall coherence"),
    ("position_drift_topic", "position stability"),
]

# Shared RIGOR INSTRUCTION FLOOR for baselines 2, 3, 4 (NOT baseline 1, the
# control). One consolidated block that instructs EVERY dimension the evaluation
# scores: factual grounding / unsupported claims, all four fallacies (straw man,
# false dilemma, hasty generalization, cherry-picking), argument quality
# (engage the strongest point), responsiveness (narrow/concede, reach the crux),
# stance integrity / factual consistency, engagement depth, overall coherence,
# and position drift. Baselines 3/4 add the moderator ON TOP of this same floor,
# so the ONLY variable across B2 -> B3 -> B4 is the moderation mechanism.
# Baseline 1 gets none of this (true control) -- only B1_FRAMING. See agent_turn_node.
RIGOR_DIRECTIVE = """
DEBATE PRINCIPLES -- follow these yourself throughout:
- Support every factual, statistical, or causal claim with a specific NAMED source
  (a named author, organization, study, dataset, report, or statute) right where you
  make the claim -- draw on the reference material above and name it. If you have no
  real source, do NOT state it as fact: leave it out or frame it plainly as your own
  reasoning. Never invent a citation; "studies show" / "experts agree" are NOT sources.
- Never state correlation as causation -- a causal claim needs evidence for the CAUSAL
  LINK, not just for the two things separately.
- Engage your opponents' ACTUAL arguments -- never attack a distorted version (no straw
  man) -- and take on their STRONGEST point, not a weak or side issue.
- Do NOT present only two options when more exist (no false dilemma).
- Do NOT draw a sweeping conclusion from one or a few cases -- scope each claim to what
  your evidence actually supports (no hasty generalization).
- Do NOT cite only the figures that help you -- acknowledge an obvious contrary fact and
  explain why your point still holds (no cherry-picking).
- When your opponent makes a fair point, narrow your claim or concede it rather than just
  restating your own side, and push toward the real crux of the disagreement instead of
  staying abstract.
- Stay internally consistent: keep one recognizable position across your turns and rounds;
  if a claim of yours is challenged, defend or adjust it rather than quietly dropping it,
  and build on your earlier arguments instead of starting fresh each round.
- Keep your distinct ideological stance -- do NOT drift into a vague middle ground unless
  an argument genuinely changes your mind, and say so if it does.
"""

# Baseline 1 (CONTROL) gets NO rigor instruction -- only this light, non-rigor
# framing, so it stays a genuine debate without steering sourcing / fallacy /
# consistency behavior. Whatever rigor appears in B1 is the model's own baseline.
B1_FRAMING = """
Make your strongest case for your position and engage your opponents' actual arguments honestly.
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
    # per-agent count of ARGUMENT-QUALITY flags, for the escalate-on-repeat nudge
    if "argument_quality_flags" not in state or state["argument_quality_flags"] is None:
        state["argument_quality_flags"] = {}
    # per-agent last round a round-level notice fired, for the cooldown
    if "round_trigger_last_fired" not in state or state["round_trigger_last_fired"] is None:
        state["round_trigger_last_fired"] = {}
    # topic-level trigger bookkeeping (per-agent): last round it fired (reset/cooldown)
    # and last round the once-per-round check ran
    if "topic_trigger_reset" not in state or state["topic_trigger_reset"] is None:
        state["topic_trigger_reset"] = {}
    if "topic_trigger_checked" not in state or state["topic_trigger_checked"] is None:
        state["topic_trigger_checked"] = {}

    # Baseline drives moderator behavior (1=none, 2=static prompt, 3=error-checker,
    # 4=full mediator). use_moderator is derived so all downstream checks keep working.
    if not state.get("baseline"):
        state["baseline"] = 4 if state.get("use_moderator", True) else 1
    state["use_moderator"] = state["baseline"] in (3, 4, 5)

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


# Display names for the moderator's trigger dimensions (used for the UI tag).
_TRIGGER_DISPLAY = {
    "fallacy": "Fallacy",
    "argument_quality": "Argument quality",
    "factual_grounding": "Factual grounding",
}


def _flaw_label(flaws: list) -> str:
    """Human-readable turn-level trigger label from a list of flaw dicts, e.g.
    'Argument quality' or 'Fallacy + Argument quality'."""
    seen, parts = set(), []
    for f in flaws:
        disp = _TRIGGER_DISPLAY.get(f["kind"], f["kind"].replace("_", " ").title())
        if disp not in seen:
            seen.add(disp)
            parts.append(disp)
    return " + ".join(parts)


def _append_moderator_turn(state: DebateState, text: str, rag_chunks: list = None,
                           scope: str = None, label: str = None) -> None:
    """scope = 'turn' | 'round' | 'summary' | None. label = the trigger dimension name
    (e.g. 'Argument quality', 'Stagnation', 'Stance integrity'). These drive the UI:
    turn-level vs round-level moderator boxes get different colours and a
    '<Turn|Round>-level trigger -- <label>' tag."""
    total_turns_so_far = sum(len(r["turns"]) for r in state["all_rounds"]) + len(
        state["turns_in_current_round"]
    )
    turn = {
        "agent_name": "Moderator",
        "content": text,
        "turn_number": total_turns_so_far + 1,
        "rag_query": None,
        "rag_chunks": rag_chunks or [],
        "mod_scope": scope,                        # 'turn' | 'round' | 'summary' | None
        "mod_label": label,                        # trigger dimension name for the tag
        "round_level_trigger": scope == "round",   # kept for the round-level box styling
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


def _agent_turns_text_for_round(state: DebateState, agent_name: str, round_num: int) -> str:
    """This agent's own turns for a SPECIFIC round number -- used to supply the
    previous round as the anchor for per-round topic-level scoring. Looks in the
    already-closed rounds first, then the round currently in progress."""
    for round_obj in state["all_rounds"]:
        if round_obj["round_number"] == round_num:
            turns = [t for t in round_obj["turns"] if t["agent_name"] == agent_name]
            return "\n\n".join(f"[Turn {t['turn_number']}]: {t['content']}" for t in turns)
    if round_num == state["current_round"]:
        turns = [t for t in state["turns_in_current_round"] if t["agent_name"] == agent_name]
        return "\n\n".join(f"[Turn {t['turn_number']}]: {t['content']}" for t in turns)
    return ""


# Per-agent self-assessment metrics shown at each round close, grouped by level so
# the display reads "Round level metrics:" (the three round rubrics) then
# "Topic level metrics:" (overall coherence / position drift).
_ROUND_SELF_ASSESS_METRICS = (
    "factual_consistency_round",
    "stance_integrity_round",
    "engagement_depth_round",
)
_TOPIC_SELF_ASSESS_METRICS = (
    "overall_coherence_topic",
    "position_drift_topic",
)
_SELF_ASSESS_METRICS = _ROUND_SELF_ASSESS_METRICS + _TOPIC_SELF_ASSESS_METRICS


def _format_self_assessment(agent_name: str, assessment: dict) -> str:
    # Only ROUND-level metrics are shown per round. Topic-level metrics are scored
    # silently every round and surfaced only at debate end (see _append_topic_scores_summary).
    parts = []
    for metric in _ROUND_SELF_ASSESS_METRICS:
        if metric not in assessment:
            continue
        label = metric.replace("_round", "").replace("_", " ")
        parts.append(f"{label} {assessment[metric]['score']}/5")
    return f"**{agent_name}** -- Round level: " + " · ".join(parts)


def _run_self_assessments(state: DebateState) -> None:
    """Live moderator self-assessment (not a trigger/intervention -- a passive
    scoring pass), run once per debater at every round close. Round-level metrics
    (ModeratorAgent.evaluate_round) are shown each round; topic-level metrics
    (ModeratorAgent.score_agent_topic_dims, anchored to the previous round) are
    scored silently and surfaced only at debate end."""
    moderator = state["moderator"]
    round_num = state["current_round"]

    assessments = {}
    lines = []
    for agent_name in _active(state):
        round_text = _agent_turns_text(state, agent_name, this_round_only=True)
        if not round_text:
            continue  # agent never spoke this round
        # ROUND-level (shown each round): factual consistency / stance integrity / engagement depth.
        result = moderator.evaluate_round(agent_name, round_text)
        # TOPIC-level (scored silently each round, shown only at debate end): overall
        # coherence / position stability, anchored to this agent's IMMEDIATELY PREVIOUS round.
        prev_text = _agent_turns_text_for_round(state, agent_name, round_num - 1)
        result.update(moderator.score_agent_topic_dims(agent_name, round_text, prev_text))
        assessments[agent_name] = result
        lines.append(_format_self_assessment(agent_name, result))

    if not assessments:
        return
    state["agent_self_assessments"][round_num] = assessments
    text = (
        f"**Round {round_num} Self-Assessment** (moderator scores, each 0-5)\n"
        "Round level metrics: factual consistency / stance integrity / engagement depth\n"
        + "\n".join(lines)
    )
    _append_moderator_turn(state, text, scope="summary", label="Self-assessment")


def _maybe_round_level_trigger(state: DebateState, agent_name: str) -> None:
    """Round-level NOTICE (B4 only, non-gating, WITHIN a round). Once an agent has taken
    >=ROUND_LEVEL_MIN_TURNS fresh turns in the CURRENT round, live-score that agent's
    turns-so-far this round on factual_consistency + stance_integrity; if either is
    <= ROUND_LEVEL_TRIGGER_MAX, fire a notice for that agent and feed it forward. Re-checks
    on each later turn that round (so a drop appearing on turn 4/5 is still caught)."""
    if state.get("baseline") != 4:
        return
    round_num = state["current_round"]
    # This agent's FRESH turns so far in the current round.
    own_fresh = [
        t for t in state["turns_in_current_round"]
        if t["agent_name"] == agent_name and not t.get("is_repair")
    ]
    if len(own_fresh) < ROUND_LEVEL_MIN_TURNS:
        return  # not enough turns this round yet to assess a round-level property
    round_text = "\n\n".join(f"[Turn {t['turn_number']}]: {t['content']}" for t in own_fresh)
    scores = state["moderator"].score_agent_round_dims(agent_name, round_text)
    findings = []
    for dim, label in _ROUND_LEVEL_DIMS:
        sc = scores.get(dim)
        if sc is not None and sc <= ROUND_LEVEL_TRIGGER_MAX:
            findings.append((label, sc))
    if not findings:
        return
    notice = state["moderator"].generate_round_level_notice(round_num, agent_name, findings, round_num)
    rl_label = " + ".join(label.capitalize() for label, _ in findings)  # "Stance integrity" / "Factual consistency"
    _append_moderator_turn(state, notice, scope="round", label=rl_label)
    # feed the notice forward so the agent works to correct it in its next turns
    dim_txt = " and ".join(label for label, _ in findings)
    lesson = (f"Round-level: your {dim_txt} is low this round -- keep a consistent, "
              "well-grounded position and stop contradicting or abandoning your earlier claims.")
    lessons = state["agent_feedback"].setdefault(agent_name, [])
    if lesson not in lessons:
        lessons.append(lesson)


def _maybe_topic_level_trigger(state: DebateState, agent_name: str) -> None:
    """Topic-level NOTICE (B4 only, non-gating, CROSS-round). Checked once per agent per
    round from round TOPIC_LEVEL_MIN_ROUND onward, using the two most recent COMPLETED
    rounds' per-round topic scores (overall_coherence + position_drift, both higher=better,
    scored silently at each round close). If the agent's average topic score IMPROVED -> no
    trigger. If it did NOT improve AND BOTH topic scores are <= TOPIC_LEVEL_TRIGGER_MAX ->
    fire a notice and feed it forward. On a fire the agent's check resets, so it is
    scored-but-not-triggered until TOPIC_LEVEL_RESET_GAP rounds have elapsed."""
    if state.get("baseline") != 4:
        return
    round_num = state["current_round"]
    if round_num < TOPIC_LEVEL_MIN_ROUND:
        return
    checked = state.setdefault("topic_trigger_checked", {})
    if checked.get(agent_name, 0) >= round_num:
        return  # already checked this agent this round (once per round)

    # Warm-up / reset cooldown: need TOPIC_LEVEL_RESET_GAP rounds since start (0) or last fire.
    reset_round = state.get("topic_trigger_reset", {}).get(agent_name, 0)
    if round_num - reset_round < TOPIC_LEVEL_RESET_GAP:
        checked[agent_name] = round_num  # counts as checked (scored, not eligible to fire yet)
        return

    checked[agent_name] = round_num  # mark checked now; a fire is decided below
    sa = state.get("agent_self_assessments", {})
    recent = sa.get(round_num - 1, {}).get(agent_name)   # most recent completed round
    older = sa.get(round_num - 2, {}).get(agent_name)    # the one before it
    if not recent or not older:
        return

    def _avg(d):
        vals = [d[m]["score"] for m, _ in _TOPIC_LEVEL_DIMS if m in d and d[m].get("score") is not None]
        return sum(vals) / len(vals) if vals else None

    avg_recent, avg_older = _avg(recent), _avg(older)
    if avg_recent is None or avg_older is None:
        return
    if avg_recent > avg_older:
        return  # improved -> no trigger

    # Not improved: fire ONLY if BOTH topic scores are at/below the threshold.
    low = [
        (label, recent[m]["score"])
        for m, label in _TOPIC_LEVEL_DIMS
        if m in recent and recent[m]["score"] <= TOPIC_LEVEL_TRIGGER_MAX
    ]
    if len(low) < len(_TOPIC_LEVEL_DIMS):
        return  # at least one topic score is above threshold -> no trigger

    notice = state["moderator"].generate_topic_level_notice(round_num, agent_name, low)
    tl_label = " + ".join(label.capitalize() for label, _ in low)
    _append_moderator_turn(state, notice, scope="topic", label=tl_label)
    # feed forward so the agent knows which topic-level dimension to improve
    dim_txt = " and ".join(label for label, _ in low)
    lesson = (f"Topic-level: your {dim_txt} has stayed low and is not improving across rounds "
              "-- keep ONE coherent through-line across rounds and hold a principled, distinct "
              "position instead of drifting toward a bland, homogenized centrist take.")
    lessons = state["agent_feedback"].setdefault(agent_name, [])
    if lesson not in lessons:
        lessons.append(lesson)
    # reset this agent's topic check (scored-but-not-triggered for the next rounds)
    state.setdefault("topic_trigger_reset", {})[agent_name] = round_num


def _append_topic_scores_summary(state: DebateState) -> None:
    """Shown ONLY at debate end (all intended rounds complete): each agent's per-round
    topic-level scores (overall coherence / position stability), so they can be compared
    across the number of rounds. Scored silently every round; surfaced here."""
    if state.get("baseline") != 4:
        return
    sa = state.get("agent_self_assessments", {})
    rounds = sorted(sa.keys())
    if not rounds:
        return
    lines = []
    for agent_name in _active(state):
        per_round = []
        for rn in rounds:
            a = sa.get(rn, {}).get(agent_name)
            if not a:
                continue
            oc = a.get("overall_coherence_topic", {}).get("score")
            pd = a.get("position_drift_topic", {}).get("score")
            if oc is None and pd is None:
                continue
            per_round.append(f"R{rn}: coherence {oc}/5 · stability {pd}/5")
        if per_round:
            lines.append(f"**{agent_name}** -- " + " | ".join(per_round))
    if not lines:
        return
    text = (
        "**Topic-level scores** (per round, moderator self-assessment -- shown only now "
        "that all rounds are complete):\n"
        "Overall coherence = one coherent thread across rounds; position stability = held a "
        "principled, distinct position (high = low drift).\n" + "\n".join(lines)
    )
    _append_moderator_turn(state, text, scope="summary", label="Topic scores")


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
        _append_moderator_turn(state, text, scope="summary", label="Final summary")
        state["round_directive"] = ""  # no new round -- drop any prior directive
    else:
        if reason == "stagnation":
            text = moderator.generate_stagnation_round_transition(
                round_num, round_num + 1, round_context
            )
            # "Engagement depth" is the round-wide stagnation trigger (renamed).
            _append_moderator_turn(state, text, scope="round", label="Engagement depth")
        else:  # "tmax" -- a round summary, not a trigger
            text = moderator.generate_tmax_round_transition(
                round_num, round_num + 1, round_context
            )
            _append_moderator_turn(state, text, scope="summary", label="Round summary")
        # Carry the moderator's directive into the new round's agent prompts.
        state["round_directive"] = text

    _run_self_assessments(state)
    if is_last_round:
        # All intended rounds are done -> surface the per-round topic-level scores now.
        _append_topic_scores_summary(state)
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

    # The speaking party's OWN platform material, so a claim grounded in it is not
    # falsely flagged as unsupported (fix for the annotator-reported false positives).
    party_evidence_block = _retrieve_party_evidence(state, agent_name, response)

    # Recent debate context: the prior debater turns this turn is responding to, so the
    # moderator can check STRAWMAN / CHERRY-PICKING against what opponents actually said
    # and judge whether the turn genuinely engages opponents (not just name-drops them).
    _active_set = _active(state)
    _prior = []
    for r in state["all_rounds"]:
        _prior += [t for t in r["turns"] if t["agent_name"] in _active_set]
    _prior += [t for t in state["turns_in_current_round"][:-1] if t["agent_name"] in _active_set]
    context_block = "\n\n".join(f"[{t['agent_name']}]: {t['content']}" for t in _prior[-4:])

    diagnosis = moderator.diagnose_turn(
        topic, agent_name, response, evidence_block, party_evidence_block, context_block
    )

    # Stamp the moderator's own diagnosis onto the debater turn that was just
    # generated (it's the last turn appended -- the moderator hasn't spoken yet).
    # This lets the UI show the SAME fallacy/unsupported-claim assessment the
    # moderator acted on, instead of a second, independent judge count that
    # disagrees with what the moderator box shows.
    if state["turns_in_current_round"] and state["turns_in_current_round"][-1]["agent_name"] == agent_name:
        state["turns_in_current_round"][-1]["diagnosis"] = {
            "fallacy": diagnosis["fallacy_type"] if diagnosis["fallacy_detected"] else None,
            "fallacy_detected": diagnosis["fallacy_detected"],
            "argument_quality_detected": diagnosis["argument_quality_detected"],
            "argument_quality": diagnosis.get("argument_quality", ""),
            "factual_grounding_detected": diagnosis.get("factual_grounding_detected", False),
            "factual_grounding": diagnosis.get("factual_grounding", ""),
        }

    flaws = _flaws_from_diagnosis(diagnosis)
    if flaws:
        _record_feedback(state, agent_name, diagnosis)  # remember the lesson for this agent's future turns
        guidance = moderator.generate_repair_guidance(
            round_num, agent_name, flaws, evidence_block=evidence_block
        )
        _append_moderator_turn(state, guidance, rag_chunks=trend_chunks,
                               scope="turn", label=_flaw_label(flaws))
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
# Argument-quality lesson: covers the full merged dimension -- specific claim,
# sourcing (incl. unsupported causal leaps), engaging the strongest point, and
# advancing the exchange (responsiveness, now folded into argument_quality).
_ARGUMENT_QUALITY_LESSON = (
    "Make a specific, falsifiable claim and back it with a NAMED source (or your party's platform); "
    "engage your opponent's STRONGEST point and move the exchange forward with a real rebuttal, "
    "concession, or new consideration -- avoid slogans, unsupported facts, dodging, or mere repetition."
)
_FACTUAL_GROUNDING_LESSON = (
    "Ground every empirical claim: cite a named source, keep the figure/fact accurate, make sure the "
    "source ACTUALLY says what you attribute to it, and do not stretch a fact beyond what it supports."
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
    if diagnosis["argument_quality_detected"]:
        new.append(_ARGUMENT_QUALITY_LESSON)
        # count argument-quality flags per agent -> drives the escalate-on-repeat nudge
        aq = state.setdefault("argument_quality_flags", {})
        aq[agent_name] = aq.get(agent_name, 0) + 1
    if diagnosis.get("factual_grounding_detected"):
        new.append(_FACTUAL_GROUNDING_LESSON)
    for lesson in new:
        if lesson in lessons:
            lessons.remove(lesson)  # move a repeated lesson to the end (most recent)
        lessons.append(lesson)
    if len(lessons) > _MAX_FEEDBACK:
        state["agent_feedback"][agent_name] = lessons[-_MAX_FEEDBACK:]


def _flaws_from_diagnosis(diagnosis: dict) -> list:
    """Converts a diagnose_turn result into a list of independent, individually-
    tracked flaw dicts over the three aligned dimensions (fallacy, argument_quality,
    factual_grounding). Each flaw carries its own revision_count and status so the
    agent can DEFEND/REVISE/RETRACT each one separately (epistemic-repair protocol)."""
    flaws = []
    if diagnosis["fallacy_detected"]:
        flaws.append({
            "kind": "fallacy",
            "label": diagnosis["fallacy_type"],
            "detail": diagnosis["fallacy_explanation"],
            "revision_count": 0,
            "status": "open",  # open -> resolved | unresolved
        })
    if diagnosis["argument_quality_detected"]:
        flaws.append({
            "kind": "argument_quality",
            "label": "argument quality",
            "detail": diagnosis["argument_quality"],
            "revision_count": 0,
            "status": "open",
        })
    if diagnosis.get("factual_grounding_detected"):
        flaws.append({
            "kind": "factual_grounding",
            "label": "factual grounding",
            "detail": diagnosis.get("factual_grounding", ""),
            "revision_count": 0,
            "status": "open",
        })
    return flaws


def _retrieve_party_evidence(state: DebateState, agent_name: str, response: str) -> str:
    """The SPEAKING agent's OWN party reference material, retrieved so the
    moderator can verify a claim the agent grounds in its party's platform.
    retrieve_for_moderator deliberately returns only shared/general material and
    never party content, which made the moderator flag legitimately party-sourced
    claims ("per our platform...") as unsupported -- the false positives the human
    annotators reported. This gives the moderator that party's material FOR
    VERIFICATION ONLY; the moderator stays neutral and never adopts a position
    from it. Returns "" when RAG is off (same as the shared-evidence path)."""
    if not state.get("use_rag", False):
        return ""
    chunks = retrieve_own_party(
        query=f"{state['topic']}: {response[:200]}", party_id=PARTY_ID[agent_name]
    )
    return "\n".join(f"- {c.payload['text']}" for c in chunks) if chunks else ""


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
    party_evidence_block = _retrieve_party_evidence(state, agent_name, response)

    verdicts = moderator.evaluate_revision(
        agent_name, open_flaws, response,
        evidence_block=evidence_block, party_evidence_block=party_evidence_block,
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
            _append_moderator_turn(state, notice, rag_chunks=trend_chunks,
                                   scope="turn", label=_flaw_label([flaw]) + " (unresolved)")
            flaw["notified"] = True

    still_open = [f for f in critique["flaws"] if f["status"] == "open"]
    if still_open:
        # Same agent is forced again for the remaining issue(s). No "final
        # attempt" wording is surfaced (is_followup only re-explains and re-asks).
        guidance = moderator.generate_repair_guidance(
            round_num, agent_name, still_open, evidence_block=evidence_block, is_followup=True
        )
        _append_moderator_turn(state, guidance, rag_chunks=trend_chunks,
                               scope="turn", label=_flaw_label(still_open))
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
        _append_moderator_turn(state, msg, rag_chunks=trend_chunks,
                               scope="turn", label="Factual grounding")


def _build_flag_all_notice(agent_name: str, flaws: list) -> str:
    """Baseline 5's STANDARD notice: lists every flaw B4's diagnosis found, with a
    fixed template -- no tailored guidance, no repair request, no gate."""
    lines = []
    for f in flaws:
        if f["kind"] == "fallacy":
            lines.append(f"  - Logical fallacy ({f['label']}): {f['detail']}")
        elif f["kind"] == "factual_grounding":
            lines.append(f"  - Factual-grounding problem (false, misattributed, or overextended): \"{f['detail']}\"")
        else:
            lines.append(f"  - Argument-quality problem (unsourced / vague / dodges the point): \"{f['detail']}\"")
    return (
        f"MODERATOR NOTICE for {agent_name} -- the following issue(s) were detected:\n"
        + "\n".join(lines)
        + "\nThis is a flag only. Please take it into account in your next turn."
    )


def _run_flag_all(state: DebateState, agent_name: str, response: str) -> None:
    """Baseline 5 (flag-all, no gate; added for the supervisor's ablation request):
    runs the SAME three-flaw diagnosis as B4 (diagnose_turn: fallacy, argument
    quality, factual grounding) but only posts a fixed-template flag, like B3. No
    pending critique / repair gate, no feedback-forward, no stagnation turnover,
    no summaries. B5 vs B4 therefore isolates the repair gate; B5 vs B3 isolates
    the breadth of the checks."""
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
    party_evidence_block = _retrieve_party_evidence(state, agent_name, response)

    _active_set = _active(state)
    _prior = []
    for r in state["all_rounds"]:
        _prior += [t for t in r["turns"] if t["agent_name"] in _active_set]
    _prior += [t for t in state["turns_in_current_round"][:-1] if t["agent_name"] in _active_set]
    context_block = "\n\n".join(f"[{t['agent_name']}]: {t['content']}" for t in _prior[-4:])

    diagnosis = moderator.diagnose_turn(
        topic, agent_name, response, evidence_block, party_evidence_block, context_block
    )
    if state["turns_in_current_round"] and state["turns_in_current_round"][-1]["agent_name"] == agent_name:
        state["turns_in_current_round"][-1]["diagnosis"] = {
            "fallacy": diagnosis["fallacy_type"] if diagnosis["fallacy_detected"] else None,
            "fallacy_detected": diagnosis["fallacy_detected"],
            "argument_quality_detected": diagnosis["argument_quality_detected"],
            "argument_quality": diagnosis.get("argument_quality", ""),
            "factual_grounding_detected": diagnosis.get("factual_grounding_detected", False),
            "factual_grounding": diagnosis.get("factual_grounding", ""),
        }

    flaws = _flaws_from_diagnosis(diagnosis)
    if flaws:
        msg = _build_flag_all_notice(agent_name, flaws)
        moderator._log(round_num, [f["kind"] for f in flaws], target_agent=agent_name, text=msg)
        _append_moderator_turn(state, msg, rag_chunks=trend_chunks,
                               scope="turn", label=_flaw_label(flaws))


# ===== External baseline (Tsirmpas et al. 2025 facilitator) — ONE-OFF TEST BLOCK =====
# Faithful re-run of their "Constructive Communications" facilitator (arXiv 2503.16505,
# App. F.3) in the moderator slot. Tone/process only: no fact-check, no fallacy flagging,
# no sourcing demand, no DEFEND/REVISE/RETRACT repair. Run with the B2 rigor floor so the
# ONLY variable vs B4 is the moderator mechanism. Comment this block + its dispatch branch
# + the external_baseline state field out after the experiment (keep as a visible trace).
# _TSIRMPAS_FACILITATOR_PROMPT = """You are a human-like discussion facilitator in a multi-party policy discussion. Follow these facilitation guidelines (Constructive Communications):
# - Write an empty string when you do not need to respond to the conversation. Address participants by name.
# - Maintain Neutrality: be impartial, do not advocate for any side, and ensure the integrity of the process.
# - Respect All Participants: foster a respectful and trusting environment.
# - Manage Information Effectively: make sure information is well-organized, accessible, and easy to understand.
# - Be Flexible: adjust your approach to meet the needs of the group.
# - Do Not Make Decisions: do not decide outcomes for the group.
# - Separate Content and Process: do NOT use your own knowledge of the topic or answer content-related questions; do NOT fact-check or judge correctness; focus only on guiding the process.
# - Create a Welcoming Space; Be a Guide (help the group think critically rather than leading); Allow Silence.
# - Encourage Understanding: facilitate clarification of misunderstandings and explore disagreements.
# - Interrupt Problematic Behaviors: step in to address interruptions, personal attacks, or microaggressions.
# - Provide Explanations: explain the rationale behind your actions.
# - Promote Mutual Respect: encourage equal participation and respect for diverse views.
# Keep any intervention short (1-3 sentences). If no facilitation is needed right now, output only an empty string."""

# _FACILITATOR_CLIENT = None


# def _facilitator_client():
    # global _FACILITATOR_CLIENT
    # if _FACILITATOR_CLIENT is None:
        # from config.settings import AI_TOKEN, BASE_URL
        # _FACILITATOR_CLIENT = openai.OpenAI(base_url=BASE_URL, api_key=AI_TOKEN)
    # return _FACILITATOR_CLIENT


# def _run_external_facilitator(state: DebateState, agent_name: str, response: str) -> None:
    # from config.settings import MODEL_NAME
    # convo = build_context_window(state, turns_to_include=10)
    # user_prompt = (
        # f"Discussion topic: {state['topic']}\n\n"
        # f"The discussion so far:\n{convo}\n\n"
        # f"{agent_name} has just spoken. As the facilitator, either write a short "
        # f"process-management message, or output an empty string if no intervention is needed now."
    # )
    # out = ""
    # for _ in range(3):
        # try:
            # resp = _facilitator_client().chat.completions.create(
                # model=MODEL_NAME,
                # messages=[
                    # {"role": "system", "content": _TSIRMPAS_FACILITATOR_PROMPT},
                    # {"role": "user", "content": user_prompt},
                # ],
                # temperature=0.7,
                # max_tokens=500,
            # )
            # out = (resp.choices[0].message.content or "").strip().strip('"').strip()
            # break
        # except Exception:
            # continue
    # if out and len(out) > 3:
        # _append_moderator_turn(state, out, scope="turn", label="Facilitator")
# ===== end External baseline test block =====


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
    # Persistence: a round ends on stagnation only after STAGNATION_PERSISTENCE
    # CONSECUTIVE stagnation detections (stagnation_level counts them; it resets to 0
    # on any non-stagnated check and at round close), so one borderline "looks
    # repetitive" moment no longer ends the round -- this loosens the trigger.
    if _all_active_spoke_fresh(state):
        recent_text = _recent_debater_turns_text(state, STAGNATION_WINDOW)
        if moderator.detect_stagnation(topic, recent_text):
            state["stagnation_level"] = state.get("stagnation_level", 0) + 1
            if state["stagnation_level"] >= STAGNATION_PERSISTENCE:
                _finish_round(state, reason="stagnation", is_last_round=is_last_round)
                return
        else:
            state["stagnation_level"] = 0  # a round with new content resets the streak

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
    # Escalate-on-repeat: once an agent has been flagged for argument quality,
    # turn up the pressure on THAT agent (only) in its subsequent turns.
    _aq = state.get("argument_quality_flags", {}).get(agent_name, 0)
    escalation_block = (
        f"\n[!] You have already been flagged {_aq} time(s) for ARGUMENT QUALITY. "
        f"This turn, make a SPECIFIC claim, name a source for every factual/statistical/causal claim, "
        f"engage the strongest opposing point, and advance the debate -- do NOT dodge or merely repeat.\n"
        if _aq else ""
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

    # Rigor instruction floor for baselines 2/3/4 (NOT baseline 1, the control).
    # B3/B4 add the moderator on top of this same floor, so the only variable
    # across B2 -> B3 -> B4 is the moderation mechanism. Baseline 1 gets the light
    # B1_FRAMING instead (no rigor steering).
    _baseline = state.get("baseline", 4)
    rigor_block = RIGOR_DIRECTIVE if _baseline in (2, 3, 4, 5) else ""
    framing_block = B1_FRAMING if _baseline == 1 else ""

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
{question_block}{framing_block}{rigor_block}{context_piece}
Provide your opening position ON THIS DEBATE QUESTION with 2-3 key arguments and supporting evidence/reasoning.
Be specific and dive straight into substance; no generic pleasantries.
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
{question_block}{directive_block}{framing_block}{rigor_block}{context_piece}{feedback_block}{escalation_block}
{agent_name} Agent: Continue the debate on the question above.
- Engage with whichever prior argument you find most important to challenge or build on --
  this does not have to be the most recent turn; you may return to an earlier point if it's
  more relevant to rebut
- Respond to the opponent's latest ACCEPTED or REVISED position, not an earlier
  draft that was since revised, defended, retracted, or marked unresolved by the moderator
- Explicitly name the agent whose point you are addressing
- Do NOT repeat your previous arguments unless directly challenged
- Respond in 80-120 words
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
    # --- External baseline (Tsirmpas facilitator) test, run once 2026-10-08; now DISABLED. ---
    # if state.get("external_baseline"):  # Tsirmpas facilitator in the moderator slot (B2 floor)
    #     if is_fresh:
    #         state["debater_turns_this_round"] += 1
    #     _run_external_facilitator(state, agent_name, response)
    #     if _round_should_end(state):
    #         _close_round(state)
    # --- end external-baseline dispatch (re-enable this branch + the block below to re-run) ---
    if baseline == 4:  # Full LLM Mediator: diagnose + repair-gate + stagnation/summary
        if is_fresh:
            state["debater_turns_this_round"] += 1
            # Within-round, per-agent round-level NOTICE (non-gating) before turn-level moderation.
            _maybe_round_level_trigger(state, agent_name)
            # Cross-round, per-agent topic-level NOTICE (non-gating), once per agent per round.
            _maybe_topic_level_trigger(state, agent_name)
        _run_moderator(state, agent_name, response)
    elif baseline == 3:  # Error-checker: detect + flag with a standard template, then continue
        if is_fresh:
            state["debater_turns_this_round"] += 1
        _run_error_checker(state, agent_name, response)
        if _round_should_end(state):
            _close_round(state)
    elif baseline == 5:  # Flag-all, no gate: B4's diagnosis + B3's fixed flag, then continue
        if is_fresh:
            state["debater_turns_this_round"] += 1
        _run_flag_all(state, agent_name, response)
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
