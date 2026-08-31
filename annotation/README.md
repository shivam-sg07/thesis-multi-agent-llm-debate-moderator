# Human Annotation UI

A standalone Flask app for collecting **human** scores on debate turns / moderator
turns / rounds, mirroring the LLM-as-judge metrics so human vs. AI can be compared.
Fully decoupled from the debate engine — it only reads a JSON transcript file.

## Run

```bash
python -m annotation.app        # or:  python annotation/app.py
# → http://127.0.0.1:5002   (debate UI stays on 5001, both can run together)
```

Flow: landing page (annotator profile) → briefing (topic + how-to) → one item per
screen (each debater turn, its moderator response if any, and a round-summary
screen at each round's end) → thank-you page. Each screen saves as you advance.

## Output (CSV)

- `data/turn_annotations.csv` — one row per debater turn: annotator profile, human
  scores (argument_quality, factual_grounding, responsiveness, fallacy,
  unsupported_claim), the LLM's scores for the same turn, plus the human's
  moderator ratings (warranted / neutral / clarity) when a moderator responded.
- `data/round_annotations.csv` — one row per agent per round: human vs. LLM
  stance_integrity / overall_coherence / position_drift.

Headers are written automatically on first save. Multiple annotators append; each
row carries a `session_id` and the annotator's name so responses stay attributable.

## Swapping in a real transcript (the whole point of the architecture)

The app renders entirely from `data/sample_transcript.json`. To use a real debate,
generate a JSON in the **same schema** and either overwrite that file or point
`TRANSCRIPT_PATH` (in `app.py`) at the new one. No other code changes.

Schema:

```jsonc
{
  "schema_version": 1,
  "debate_id": "…",
  "topic": { "name": "…", "agents": ["Republican","Democratic","Libertarian"],
             "moderator": true, "rag": true, "description": "…" },
  "items": [
    // a debater turn (+ optional moderator response)
    {
      "type": "turn",
      "round": 1,
      "agent": {
        "turn_number": 8, "agent_name": "Republican", "is_opening": false,
        "content": "…the dialogue…",
        "llm_scores": { "argument_quality": 5.0, "factual_grounding": 3.0,
                        "responsiveness": 5.0,          // null on the opening turn → shown as N/A
                        "fallacy": "unsupported_causal_claim",  // or null for none
                        "unsupported_claim": true }
      },
      "moderator": {                                     // or null if the turn wasn't flagged
        "turn_number": 9, "content": "…", "tag": "fallacy+unsupported_claim (L1) -> Republican"
      }
    },
    // a round boundary
    {
      "type": "round_end",
      "round": 1,
      "agents": [
        { "agent_name": "Republican",
          "llm_scores": { "stance_integrity": 5.0, "overall_coherence": 3.8, "position_drift": 3.3 } }
        // …one per agent
      ]
    }
  ]
}
```

Notes:
- `moderator: null` → the UI shows "no intervention" and skips moderator rating.
- `is_opening: true` → responsiveness is auto-set to N/A (nothing to respond to yet).
- Metric definitions live in `CONFIG` in `app.py`; edit there to add/rename a metric
  (the UI and CSV follow).

## Current placeholder data

`sample_transcript.json` contains a hand-picked subset of debate `615ec865d0b7`:
rounds 1 & 2, one turn per agent each round (6 turns) + the two round summaries.
Round 3 is intentionally omitted. Replace it with a generated transcript later.
