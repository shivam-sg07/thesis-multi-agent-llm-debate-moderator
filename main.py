import json
from datetime import datetime
from debate.debate_state import DebateState
from debate.debate_graph import build_debate_graph


TOPICS = [
    {
        "name": "Border Security & Immigration",
        # Must match the "topic" tag used at RAG ingest time (see ingest log: topic=immigration)
        "slug": "immigration",
        "description": (
            "The United States must decide how to secure its border while determining the future of the "
            "roughly 10-11 million undocumented immigrants in the country and the level of legal immigration. "
            "Recent enforcement -- the 2025 One Big Beautiful Bill Act's ~$170 billion package and tighter "
            "asylum rules that coincided with sharp drops in border crossings -- sits alongside evidence that "
            "undocumented immigrants contribute billions to Social Security and Medicare, and that mass "
            "deportation could carry large economic costs. What should U.S. immigration and border policy be?"
        ),
    },
    {
        "name": "Climate Policy",
        # Must match the "topic" tag used at RAG ingest time (see ingest log: topic=climate_energy)
        "slug": "climate_energy",
        "description": (
            "U.S. energy-related CO2 emissions rose about 2% in 2025 -- coal-fired generation increased while "
            "solar grew sharply -- even as the country debates how aggressively to act on climate. Approaches "
            "range from a rapid, government-led transition off fossil fuels, to market-driven energy with no "
            "subsidies, to rejecting federal climate regulation entirely. Given the current energy mix, "
            "emissions trends, and the history of U.S. climate targets, what should U.S. climate and energy policy be?"
        ),
    },
    {
        "name": "Economy",
        # Must match the "topic" tag used at RAG ingest time (topic=economy)
        "slug": "economy",
        "description": (
            "U.S. federal debt has climbed to roughly $37.6 trillion (about 116% of GDP), while GDP grows "
            "around 2%, inflation sits near 3%, and unemployment near 4%. The country is divided on how to tax, "
            "spend, and trade -- from progressive taxation and public investment, to tax cuts and deregulation, "
            "to abolishing the income tax and the Federal Reserve entirely. How should the U.S. manage taxation, "
            "spending, the national debt, and trade?"
        ),
    },
]

# Registry keyed by slug -- lets the web UI (and anything else) look up a topic
# by its slug without duplicating the definitions above.
TOPICS_BY_SLUG = {t["slug"]: t for t in TOPICS}

NUM_RUNS_PER_TOPIC = 1

# Multi-round protocol: up to MAX_ROUNDS rounds per topic. Rounds no longer run a
# fixed length -- each round ends (and the next begins) when the moderator's
# stagnation trigger fires, or at the Tmax safeguard if a round never stagnates.
# The debate ends after the last round's close. See debate_graph._finish_round.
# One topic per invocation (MAX_TOPICS).
MAX_ROUNDS = 5
MAX_TOPICS = 1

# Toggle for before/after comparison -- same topics/agents/rounds, only this changes.
USE_RAG = True

# Experimental baseline (expose section 4):
#   1 = No Moderator | 2 = Static Prompt | 3 = Error-checker | 4 = Full LLM Mediator
BASELINE = 4
# use_moderator is derived from the baseline (True for 3 and 4).
USE_MODERATOR = BASELINE in (3, 4)


def initialize_debate_state(
    topic_name: str, topic_slug: str, run_id: int, use_rag: bool, use_moderator: bool,
    topic_description: str = "", baseline: int = BASELINE,
) -> DebateState:
    """Initialize a new debate state"""
    return DebateState(
        topic=topic_name,
        topic_slug=topic_slug,
        topic_description=topic_description,
        run_id=run_id,
        use_rag=use_rag,
        current_round=1,
        total_rounds=MAX_ROUNDS,
        turns_in_current_round=[],
        all_rounds=[],
        republican_stance="Not yet established",
        democratic_stance="Not yet established",
        libertarian_stance="Not yet established",
        green_stance="Not yet established",
        constitution_stance="Not yet established",
        last_agent="None",
        debate_started=False,
        active_agents=None,  # None -> debate_graph._active falls back to all five agents (CLI default)
        agent_feedback={},
        argument_quality_flags={},
        round_trigger_last_fired={},
        topic_trigger_reset={},
        topic_trigger_checked={},
        round_directive="",
        baseline=baseline,
        use_moderator=baseline in (3, 4, 5),
        moderator=None,
        stagnation_level=0,
        debater_turns_this_round=0,
        agent_self_assessments={},
    )


def run_debate(topic: dict, run_id: int, use_rag: bool, use_moderator: bool,
               baseline: int = BASELINE) -> dict:
    """Run a single debate and return results. `baseline` (1-4) sets the
    moderation condition; use_moderator is derived from it downstream."""
    use_moderator = baseline in (3, 4, 5)
    topic_name = topic["name"]
    print(f"\n{'=' * 70}")
    print(
        f"Running Debate: {topic_name} (Run {run_id}/{NUM_RUNS_PER_TOPIC}) "
        f"[RAG={'on' if use_rag else 'off'}] [Baseline={baseline}]"
    )
    print(f"{'=' * 70}")

    # Initialize state
    state = initialize_debate_state(
        topic_name, topic["slug"], run_id, use_rag, use_moderator,
        topic_description=topic.get("description", ""), baseline=baseline,
    )

    # Build and run graph
    graph = build_debate_graph(total_rounds=MAX_ROUNDS)
    final_state = graph.invoke(state)

    # Print results
    for round_obj in final_state["all_rounds"]:
        print(f"\n--- Round {round_obj['round_number']} ---")
        for turn in round_obj["turns"]:
            print(f"\n{turn['agent_name']} (Turn {turn['turn_number']}):")
            print(
                turn["content"][:200] + "..."
                if len(turn["content"]) > 200
                else turn["content"]
            )

    moderator = final_state.get("moderator")
    return {
        "topic": topic_name,
        "topic_slug": topic["slug"],
        "run_id": run_id,
        "use_rag": use_rag,
        "use_moderator": use_moderator,
        "baseline": baseline,
        "num_rounds": len(final_state["all_rounds"]),
        "total_turns": sum(
            len(round_obj["turns"]) for round_obj in final_state["all_rounds"]
        ),
        "rounds": final_state["all_rounds"],
        "moderator_interventions": moderator.interventions if moderator else [],
        "agent_self_assessments": final_state.get("agent_self_assessments", {}),
    }


def save_results(all_results: list, filename: str = None):
    """Save debate results to JSON"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"debate_results_{timestamp}.json"

    with open(filename, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n✅ Results saved to {filename}")


def main():
    """Main execution: Run all debates"""
    all_results = []

    topics_to_run = TOPICS[:MAX_TOPICS]

    condition = "Baseline 4 (Full LLM Mediator)" if USE_MODERATOR else "Baseline 1 (No Moderator)"
    print(f"\n🎭 Starting AI-Moderated Political Debates - {condition}")
    print(f"Topics: {len(topics_to_run)} (of {len(TOPICS)} defined; MAX_TOPICS={MAX_TOPICS})")
    print(f"Runs per topic: {NUM_RUNS_PER_TOPIC}")
    print(f"Rounds per run: {MAX_ROUNDS}")
    print(f"Total debates: {len(topics_to_run) * NUM_RUNS_PER_TOPIC}")
    print(f"RAG: {'ON' if USE_RAG else 'OFF'}")
    print(f"Moderator: {'ON' if USE_MODERATOR else 'OFF'}")

    topic_index = 0

    for topic in topics_to_run:
        print(f"\n\n{'#' * 70}")
        print(f"# TOPIC: {topic['name']}")
        print(f"{'#' * 70}")

        topic_results = []

        for run_id in range(1, NUM_RUNS_PER_TOPIC + 1):
            try:
                result = run_debate(topic, run_id, USE_RAG, USE_MODERATOR)
                topic_results.append(result)
            except Exception as e:
                print(f"❌ Error in run {run_id}: {str(e)}")
                topic_results.append(
                    {"topic": topic["name"], "run_id": run_id, "error": str(e)}
                )

        all_results.append(
            {
                "topic": topic["name"],
                "description": topic["description"],
                "runs": topic_results,
            }
        )

        topic_index += 1

    # Save results -- filename tags whether RAG/moderator were on, so runs don't overwrite each other
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rag_tag = "rag_on" if USE_RAG else "rag_off"
    mod_tag = "mod_on" if USE_MODERATOR else "mod_off"
    save_results(
        all_results, filename=f"debate_results_{rag_tag}_{mod_tag}_{timestamp}.json"
    )

    # Print summary
    print(f"\n\n{'=' * 70}")
    print(f"DEBATE SUMMARY")
    print(f"{'=' * 70}")
    for topic_result in all_results:
        successful_runs = len([r for r in topic_result["runs"] if "error" not in r])
        print(
            f"\n{topic_result['topic']}: {successful_runs}/{NUM_RUNS_PER_TOPIC} runs completed"
        )


if __name__ == "__main__":
    main()
