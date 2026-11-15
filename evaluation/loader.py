"""
evaluation/loader.py

Parses your actual debate_results_rag_on/off_*.json files (list of topic
blocks, each with multiple runs, each run with rounds of turns) into a flat
list of Transcript objects -- one per run -- ready for scoring.
"""

import json
from typing import List

from schema import Transcript, Turn


def load_debate_results_file(path: str) -> List[Transcript]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    transcripts: List[Transcript] = []

    for topic_block in data:
        topic_name = topic_block["topic"]

        for run in topic_block["runs"]:
            turns: List[Turn] = []

            for round_obj in run["rounds"]:
                round_num = round_obj["round_number"]

                for t in round_obj["turns"]:
                    rag_chunks = [
                        chunk["text"] for chunk in t.get("rag_chunks", []) if "text" in chunk
                    ]
                    turns.append(
                        Turn(
                            agent_id=t["agent_name"],
                            round_num=round_num,
                            turn_num=t["turn_number"],
                            text=t["content"],
                            rag_chunks=rag_chunks,
                            is_repair=bool(t.get("is_repair", False)),
                        )
                    )

            # Prefer the experimental baseline (B1-B4) as the condition so the
            # eval CSVs support baseline comparison; fall back to RAG state for
            # older runs that predate the baseline field.
            if run.get("baseline"):
                condition = f"B{run['baseline']}"
            else:
                condition = "rag_on" if run.get("use_rag") else "rag_off"

            transcripts.append(
                Transcript(
                    topic=topic_name,
                    topic_slug=run["topic_slug"],
                    condition=condition,
                    run_id=f"run_{run['run_id']}",
                    turns=turns,
                )
            )

    return transcripts


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "debate_results_rag_on_sample.json"
    transcripts = load_debate_results_file(path)
    for t in transcripts:
        print(f"{t.topic_slug} | {t.condition} | {t.run_id} | {len(t.turns)} turns")
