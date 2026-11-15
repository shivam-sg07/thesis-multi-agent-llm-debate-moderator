#!/bin/zsh
# waits for the B5 debates to finish, then scores them (turn + round level, Llama judge)
cd "$(dirname $0)/../.."
while pgrep -f run_b5_flagall.py >/dev/null; do sleep 60; done
venv/bin/python revision/scripts/rescore.py --task turns_full --source runs/revision_b5_flagall.json --tag _B5 > revision/logs/b5_turns.log 2>&1
venv/bin/python revision/scripts/rescore.py --task rounds_full --source runs/revision_b5_flagall.json --tag _B5 > revision/logs/b5_rounds.log 2>&1
# second pass fills any items that failed on the endpoint
venv/bin/python revision/scripts/rescore.py --task turns_full --source runs/revision_b5_flagall.json --tag _B5 >> revision/logs/b5_turns.log 2>&1
venv/bin/python revision/scripts/rescore.py --task rounds_full --source runs/revision_b5_flagall.json --tag _B5 >> revision/logs/b5_rounds.log 2>&1
echo B5 SCORING DONE
