import json

# ---------- INPUT & OUTPUT FILES ----------
INPUT_JSON = (
    "debate_results_rag_on_20260716_143625.json"  # Replace with your JSON filename
)
OUTPUT_TXT = "output.txt"

# ---------- LOAD JSON ----------
with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

# ---------- WRITE OUTPUT ----------
with open(OUTPUT_TXT, "w", encoding="utf-8") as out:
    for topic_data in data:
        topic = topic_data.get("topic", "")

        for run in topic_data.get("runs", []):
            for round_data in run.get("rounds", []):
                round_number = round_data.get("round_number", "")

                for turn in round_data.get("turns", []):
                    agent_name = turn.get("agent_name", "")
                    content = turn.get("content", "").replace("\n", " ").strip()
                    turn_number = turn.get("turn_number", "")

                    out.write(f"topic: {topic}\n")
                    out.write(f"round number: {round_number}\n")
                    out.write(f"agent name: {agent_name}\n")
                    out.write(f"content: {content}\n")
                    out.write(f"turn no: {turn_number}\n")
                    out.write("-" * 80 + "\n")

print(f"Extraction completed! Output saved to {OUTPUT_TXT}")
