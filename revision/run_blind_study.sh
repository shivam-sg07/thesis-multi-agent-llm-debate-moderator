#!/bin/zsh
# Blind cross-condition annotation study, run locally. Ratings are saved to
#   revision/results/blind_study/csv/turn_annotations.csv
# Other devices on the same Wi-Fi can open http://<this Mac's IP>:5004
cd "$(dirname "$0")/.."
if lsof -iTCP:5004 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port 5004 is already in use (the study is probably already running in another terminal)."
  echo "Either open http://127.0.0.1:5004 directly, or stop it first with:  pkill -f annotation.app"
  exit 1
fi
IP=$(ipconfig getifaddr en0 2>/dev/null)
echo "On this Mac:           http://127.0.0.1:5004"
[ -n "$IP" ] && echo "Other devices (Wi-Fi): http://$IP:5004"
echo "Stop with Ctrl+C. Ratings: revision/results/blind_study/csv/turn_annotations.csv"
DATABASE_URL=sqlite:///revision/results/blind_study/blind.db \
BLIND_MODE=1 \
CSV_DIR=revision/results/blind_study/csv \
TRANSCRIPT_PATH=revision/results/blind_study/blind_transcript.json \
PORT=5004 \
caffeinate -dims venv/bin/python -m annotation.app
