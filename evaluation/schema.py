"""
evaluation/schema.py

Data structures matching your actual debate_results_*.json format:

[
  {
    "topic": "...", "description": "...",
    "runs": [
      {
        "topic_slug": "immigration", "run_id": 1, "use_rag": true,
        "rounds": [
          {"round_number": 1, "turns": [
            {"agent_name": "Republican", "content": "...", "turn_number": 1,
             "rag_chunks": [{"text": "..."}, ...]},
            ...
          ]}
        ]
      }
    ]
  },
  ...
]
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Turn:
    agent_id: str                       # from "agent_name" (e.g. "Republican")
    round_num: int                      # from parent round's "round_number"
    turn_num: int                       # from "turn_number" (global across debate)
    text: str                           # from "content"
    rag_chunks: List[str] = field(default_factory=list)  # flattened .text from rag_chunks
    is_repair: bool = False             # DEFEND/REVISE/RETRACT turn (not a fresh argument)


@dataclass
class Transcript:
    topic: str                          # human-readable, e.g. "Border Security & Immigration"
    topic_slug: str                     # e.g. "immigration" -- matches data/trends/<slug>
    condition: str                      # "rag_on" or "rag_off" for now
    run_id: str                         # e.g. "run_1"
    turns: List[Turn] = field(default_factory=list)

    def turns_up_to(self, turn_num: int) -> List[Turn]:
        """Causal/blind view: all turns up to and including turn_num (Option A)."""
        return [t for t in self.turns if t.turn_num <= turn_num]

    def agent_turns_in_round(self, agent_id: str, round_num: int) -> List[Turn]:
        return [t for t in self.turns if t.agent_id == agent_id and t.round_num == round_num]
