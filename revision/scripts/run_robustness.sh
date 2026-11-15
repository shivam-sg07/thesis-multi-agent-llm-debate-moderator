#!/bin/zsh
# moderator-robustness experiments (wrong flags, party swap); resume-aware, each on its own Qdrant copy
cd "$(dirname "$0")/../.."
venv/bin/python revision/scripts/exp_party_swap.py > revision/logs/party_swap.log 2>&1 &
venv/bin/python revision/scripts/exp_wrong_flags.py > revision/logs/wrong_flags.log 2>&1 &
wait
# second pass fills items that failed on the endpoint
venv/bin/python revision/scripts/exp_party_swap.py >> revision/logs/party_swap.log 2>&1
venv/bin/python revision/scripts/exp_wrong_flags.py >> revision/logs/wrong_flags.log 2>&1
echo ROBUSTNESS DONE
