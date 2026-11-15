from typing import Any, TypedDict, List, Optional


class RAGChunk(TypedDict):
    party_id: Optional[str]
    topic: Optional[str]
    source_type: Optional[str]
    text: str


class Turn(TypedDict):
    agent_name: str
    content: str
    turn_number: int
    rag_query: Optional[
        str
    ]  # None when use_rag=False or on the opening turn's fallback
    rag_chunks: List[RAGChunk]  # empty list when use_rag=False


class Round(TypedDict):
    round_number: int
    turns: List[Turn]


class DebateState(TypedDict):
    topic: str
    topic_slug: str  # matches the RAG "topic" tag, e.g. "immigration" (topic itself is a display string)
    topic_description: str  # the framed debate question shown to agents in the opening + continue prompts
    run_id: int
    use_rag: bool
    current_round: int
    total_rounds: int
    turns_in_current_round: List[Turn]
    all_rounds: List[Round]
    republican_stance: str
    democratic_stance: str
    libertarian_stance: str
    green_stance: str
    constitution_stance: str
    last_agent: str
    debate_started: bool

    # --- dynamic turn-selection state (added for non-round-robin orchestration) ---
    turns_since_spoke: (
        dict  # agent_name -> int, turns elapsed since they last spoke ("hunger")
    )
    challenged: dict  # agent_name -> bool, True if voluntarily named/addressed in the most recent turn (excludes the mandatory "respond to X" mention)
    speaker_history: list  # list of agent_names in speaking order, used to detect/break 2-agent ping-pong loops
    active_agents: list  # the subset of AGENT_ORDER participating in THIS debate (2-5). Defaults to the full list; the web UI sets a subset. See debate_graph._active.

    # agent_name -> list[str] of concise "lessons" from the moderator's past
    # critiques of that agent (e.g. "cite a source for every statistic", "don't
    # state correlation as causation"). Injected into that agent's future prompts
    # so it is actively pushed not to repeat the same class of error -- the
    # feedback-forward mechanism aimed at improving quality over the debate.
    agent_feedback: dict

    # Per-agent count of argument-quality flags (drives the escalate-on-repeat nudge)
    # and the last round a round-level notice fired for that agent (drives the
    # round-level trigger's per-agent cooldown). Declared as real channels so they
    # PERSIST across turns -- otherwise LangGraph drops these runtime-added keys.
    argument_quality_flags: dict
    round_trigger_last_fired: dict

    # Topic-level trigger (cross-round, per-agent, B4 only): the last round a topic
    # notice fired for each agent (drives the 2-round reset/cooldown) and the last
    # round the once-per-round topic check ran. Declared as real channels so they
    # PERSIST across turns -- otherwise LangGraph drops these runtime-added keys.
    topic_trigger_reset: dict
    topic_trigger_checked: dict

    # Multi-round protocol: when the moderator ends a round (stagnation or Tmax)
    # and opens a new one, its transition text is stored here and injected into
    # every agent prompt in the new round as a directive they must follow. Empty
    # in round 1 and after the final round. See debate_graph._finish_round.
    round_directive: str

    # Which experimental baseline this run uses (expose section 4):
    #   1 = No Moderator (control)         -- no intervention, no static prompt
    #   2 = Static Prompt                  -- one-time rigor directive to agents, no moderator
    #   3 = Error-checker Moderator        -- detects fallacy/unsupported/factual error, flags
    #                                         with a STANDARD template; no summaries/adaptation/repair
    #   4 = Full LLM Mediator              -- the full epistemic-repair pipeline
    # use_moderator is derived: True for baselines 3 and 4.
    baseline: int

    # --- External baseline (Tsirmpas et al. 2025 facilitator) test, one-off; DISABLED after the 2026-10-08 run ---
    # When True, the moderator slot runs their tone/process facilitator instead of our
    # epistemic mediator. Declared field so LangGraph preserves it (re-enable to re-run).
    # external_baseline: bool

    # --- moderator state (expose section 3.2) ---
    use_moderator: bool
    # lazily-created ModeratorAgent instance -- not JSON-serialized. Its .interventions
    # list IS the "Moderator Context Window" / intervention log (see main.py save_results).
    moderator: Any
    stagnation_level: int  # 0 = no active escalation; 1/2/3 = primary/secondary/tertiary this round
    debater_turns_this_round: int  # counts only debater turns (Tmin/Tmax refer to these, not moderator turns)

    # --- epistemic repair protocol (single outstanding critique gates the debate) ---
    # None when nothing is outstanding. Otherwise:
    #   {"agent_name": str,
    #    "flaws": [ {"kind": "fallacy"|"unsupported_claim", "label": str,
    #                "detail": str, "revision_count": int (0/1/2),
    #                "status": "open"|"resolved"|"unresolved", ...}, ... ],
    #    "guidance_history": list[str]}
    # While set, agent_turn_node forces agent_name to speak next and their turn
    # must resolve EACH open flaw (DEFEND/REVISE/RETRACT, chosen independently
    # per flaw) before anyone introduces a new argument. The critique clears
    # only when every flaw is resolved or budget-exhausted -- see
    # debate_graph._resolve_pending_critique.
    pending_critique: Optional[dict]

    # round_number -> agent_name -> {"stance_integrity_round": {...}, "overall_coherence_topic": {...},
    # "position_drift_topic": {...}}. Populated once per agent at every round close
    # (see debate_graph._finish_round / ModeratorAgent.evaluate_round + score_agent_topic_dims).
    agent_self_assessments: dict
