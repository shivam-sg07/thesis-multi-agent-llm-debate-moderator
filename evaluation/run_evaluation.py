"""
evaluation/run_evaluation.py

Usage:
    python run_evaluation.py debate_results_rag_on_20260711_214010.json
    python run_evaluation.py debate_results_rag_on_....json debate_results_rag_off_....json

Loads each debate_results_*.json file via loader.load_debate_results_file,
then scores every transcript turn-by-turn / round-by-round / topic-by-topic.

CRASH SAFETY: each individual row (one turn, one agent-round, or one
agent-topic) is appended to its CSV the moment it's computed -- not batched
per-transcript. If the run crashes or you Ctrl+C partway through, everything
computed up to that exact point is already on disk in ./eval_out/. Re-running
the same command re-scores from scratch and appends again (no dedup), so if
you're resuming after a crash, clear ./eval_out/ first, or only pass files
you haven't fully processed yet.
"""

import os
import sys

# Running this as `python evaluation/run_evaluation.py` only puts evaluation/
# on sys.path, not the project root -- so `config.judge_config` (a sibling of
# evaluation/) isn't importable without this. Add project root explicitly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from loader import load_debate_results_file
from scorer import score_turn, score_round, score_topic, _agent_ids, _round_nums

OUT_DIR = "eval_out"


def _flatten(row: dict) -> dict:
    clean = {
        k: v
        for k, v in row.items()
        if not k.endswith("_checks") and k != "fallacy_types"
    }
    if "fallacy_types" in row:
        clean["fallacy_types"] = ",".join(row["fallacy_types"])
    return clean


def _append_row(row: dict, filename: str):
    """Appends a single row to its CSV immediately, creating the file/header on first write."""
    path = os.path.join(OUT_DIR, filename)
    df = pd.DataFrame([_flatten(row)])
    write_header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=write_header, index=False)


def main(paths: list[str]):
    os.makedirs(OUT_DIR, exist_ok=True)

    n_turn, n_round, n_topic = 0, 0, 0

    for path in paths:
        transcripts = load_debate_results_file(path)
        print(f"\n=== {path}: {len(transcripts)} transcript(s) to score ===")

        for i, transcript in enumerate(transcripts, 1):
            print(
                f"\n[{i}/{len(transcripts)}] {transcript.topic_slug} | {transcript.condition} | "
                f"{transcript.run_id} ({len(transcript.turns)} turns)"
            )

            # --- turn-level: save each turn's row the instant it's scored ---
            for turn in transcript.turns:
                row = score_turn(transcript, turn)
                if row is not None:
                    _append_row(row, "turn_scores.csv")
                    n_turn += 1
                    print(
                        f"    [saved] turn {turn.turn_num} ({turn.agent_id})  (total turn rows: {n_turn})"
                    )

            # --- round-level: save each agent-round's row the instant it's scored ---
            for agent_id in _agent_ids(transcript):
                for round_num in _round_nums(transcript):
                    row = score_round(transcript, agent_id, round_num)
                    if row is not None:
                        _append_row(row, "round_scores.csv")
                        n_round += 1
                        print(
                            f"    [saved] round {round_num} ({agent_id})  (total round rows: {n_round})"
                        )

            # --- topic-level: save each agent's row the instant it's scored ---
            for agent_id in _agent_ids(transcript):
                row = score_topic(transcript, agent_id)
                if row is not None:
                    _append_row(row, "topic_scores.csv")
                    n_topic += 1
                    print(
                        f"    [saved] topic summary ({agent_id})  (total topic rows: {n_topic})"
                    )

    print(
        f"\nDone. Final totals: {n_turn} turn rows, {n_round} round rows, {n_topic} topic rows."
    )
    print(f"CSVs: ./{OUT_DIR}/turn_scores.csv, round_scores.csv, topic_scores.csv")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
