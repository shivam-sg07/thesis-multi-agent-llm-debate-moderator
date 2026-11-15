#!/bin/zsh
# Long re-scoring jobs for the supervisor feedback (resume-aware; safe to restart).
cd "$(dirname "$0")/../.."
L=revision/logs
( venv/bin/python revision/scripts/rescore.py --task fc > $L/fc_llama.log 2>&1
  venv/bin/python revision/scripts/rescore.py --task fc_nomod --conditions B3,B4 > $L/fc_nomod_llama.log 2>&1 ) &
( venv/bin/python revision/scripts/rescore.py --task fallacy --judge Qwen/Qwen3.8-27B > $L/fallacy_qwen.log 2>&1
  venv/bin/python revision/scripts/rescore.py --task fc --judge Qwen/Qwen3.8-27B > $L/fc_qwen.log 2>&1 ) &
wait
echo ALL_RESCORING_DONE
