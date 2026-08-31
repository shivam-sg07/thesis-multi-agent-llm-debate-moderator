"""
Aggregates turn/round/topic debate scores per LLM model (across all agents,
topics, and runs) and plots one comparison chart showing which model
performed best overall.

Reads eval_out/turn_scores.csv, round_scores.csv, topic_scores.csv.
Each file has ordinary CSV rows interrupted by bare "model name" marker
lines (no commas) that indicate which model the following rows belong to.

Run: python3 analyze_model_performance.py
Output: model_performance_comparison.png (repo root)
"""

import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

EVAL_DIR = Path(__file__).parent / "eval_out"
OUT_PNG = Path(__file__).parent / "model_performance_comparison.png"

# Short display names for the long HF model IDs.
MODEL_LABELS = {
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "zai-org/GLM-5.2-FP8": "GLM-5.2",
    "google/gemma-4-31B-it": "Gemma-4-31B",
    "MiniMaxAI/MiniMax-M3-MXFP8": "MiniMax-M3",
}

# Categorical palette, fixed order (dataviz skill default, slots 1-4).
MODEL_COLORS = {
    "meta-llama/Llama-3.1-8B-Instruct": "#2a78d6",  # blue
    "zai-org/GLM-5.2-FP8": "#008300",               # green
    "google/gemma-4-31B-it": "#e87ba4",             # magenta
    "MiniMaxAI/MiniMax-M3-MXFP8": "#eda100",        # yellow
}

INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"


def load_marker_csv(path: Path) -> pd.DataFrame:
    """Parse a CSV where blocks of rows are preceded by a bare model-name line."""
    lines = path.read_text().splitlines(keepends=True)
    header, body = lines[0], lines[1:]

    blocks, model, buf = [], None, []
    for line in body:
        if "," not in line:
            if buf:
                blocks.append((model, buf))
            model, buf = line.strip(), []
        else:
            buf.append(line)
    if buf:
        blocks.append((model, buf))

    frames = []
    for model, buf in blocks:
        df = pd.read_csv(io.StringIO(header + "".join(buf)))
        df["model"] = model
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    turn = load_marker_csv(EVAL_DIR / "turn_scores.csv")
    round_ = load_marker_csv(EVAL_DIR / "round_scores.csv")
    topic = load_marker_csv(EVAL_DIR / "topic_scores.csv")

    # Per-model means, collapsing across agent/topic/round/run as instructed
    # (every agent in a debate is treated the same when scoring a model).
    turn_avg = turn.groupby("model")[
        ["argument_quality", "factual_grounding", "responsiveness", "fallacy_count"]
    ].mean()
    round_avg = round_.groupby("model")[
        ["factual_consistency_round", "stance_integrity_round"]
    ].mean()
    topic_avg = topic.groupby("model")[["overall_coherence_topic"]].mean()

    models = list(MODEL_LABELS.keys())
    stats = pd.DataFrame(index=models)
    stats["Argument\nQuality"] = turn_avg["argument_quality"]
    stats["Factual\nGrounding"] = turn_avg["factual_grounding"]
    stats["Responsiveness"] = turn_avg["responsiveness"]
    stats["Factual\nConsistency"] = round_avg["factual_consistency_round"]
    stats["Stance\nIntegrity"] = round_avg["stance_integrity_round"]
    stats["Overall\nCoherence"] = topic_avg["overall_coherence_topic"]
    # Fallacy count is "lower is better" in the raw data; invert it onto the
    # same 0-5 "higher is better" scale so every line on the chart reads the
    # same direction.
    stats["Fallacy\nControl"] = 5 - turn_avg["fallacy_count"]
    stats["Overall\nComposite"] = stats.mean(axis=1)

    categories = list(stats.columns)
    x = range(len(categories))

    fig, ax = plt.subplots(figsize=(13, 7), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    for model in models:
        values = stats.loc[model, categories].to_list()
        ax.plot(
            x,
            values,
            marker="o",
            markersize=6,
            linewidth=2,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
            zorder=3,
        )

    # Emphasize the composite column as the headline takeaway.
    ax.axvspan(len(categories) - 1.5, len(categories) - 0.5, color=GRID, alpha=0.5, zorder=1)

    ax.set_xticks(list(x))
    ax.set_xticklabels(categories, fontsize=9, color=SECONDARY_INK)
    ax.set_ylim(0, 5.5)
    ax.set_ylabel("Score (0-5, higher = better)", fontsize=10, color=SECONDARY_INK)
    ax.set_title(
        "Debate Performance by Model — Turn, Round & Topic Scores (RAG-on)",
        fontsize=14,
        color=INK,
        fontweight="bold",
        pad=16,
    )

    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="both", colors=MUTED, length=0)

    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=len(models),
        frameon=False,
        fontsize=10,
    )
    for text in legend.get_texts():
        text.set_color(INK)

    fig.text(
        0.5,
        0.005,
        "Fallacy Control = 5 - avg. fallacies/turn (inverted so higher is always better)",
        ha="center",
        fontsize=8,
        color=MUTED,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT_PNG, dpi=200, facecolor=SURFACE)
    print(f"Saved chart to {OUT_PNG}")

    ranking = stats["Overall\nComposite"].sort_values(ascending=False)
    print("\nOverall composite ranking (0-5, higher = better):")
    for model, score in ranking.items():
        print(f"  {MODEL_LABELS[model]:<14} {score:.2f}")


if __name__ == "__main__":
    main()
