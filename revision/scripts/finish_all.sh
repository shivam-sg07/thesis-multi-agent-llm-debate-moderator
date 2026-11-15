#!/bin/zsh
# waits for every revision job, fills failed Qwen items with a larger output budget, then builds the summary
cd /Users/shivamgupta/Desktop/Thesis
while pgrep -f run_rescoring.sh >/dev/null; do sleep 120; done
venv/bin/python revision/scripts/rescore.py --task fallacy --judge Qwen/Qwen3.8-27B --max_tokens 3000 >> revision/logs/fallacy_qwen.log 2>&1
venv/bin/python revision/scripts/rescore.py --task fc --judge Qwen/Qwen3.8-27B --max_tokens 3000 >> revision/logs/fc_qwen.log 2>&1
venv/bin/python revision/scripts/rescore.py --task fc >> revision/logs/fc_llama.log 2>&1
venv/bin/python revision/scripts/rescore.py --task fc_nomod --conditions B3,B4 >> revision/logs/fc_nomod_llama.log 2>&1
while pgrep -f "score_b5_when_done|run_robustness" >/dev/null; do sleep 120; done
venv/bin/python revision/scripts/analyze_revision.py > revision/logs/summary.log 2>&1
echo ALL REVISION JOBS DONE
