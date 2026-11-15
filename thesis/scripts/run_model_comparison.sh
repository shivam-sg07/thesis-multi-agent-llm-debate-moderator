#!/bin/zsh
# Launches every (role, model) pair of the model-selection benchmark in parallel.
cd "$(dirname "$0")/../.."
L=thesis/data/model_comparison/logs
run() { venv/bin/python thesis/scripts/model_comparison.py --role $1 --model $2 > $L/$1__${2//\//_}.log 2>&1 & }
for m in meta-llama/Llama-3.3-70B-Instruct openai/gpt-oss-120b deepseek-ai/DeepSeek-V4.1-Flash Qwen/Qwen3.8-27B; do run judge $m; done
for m in meta-llama/Llama-3.3-70B-Instruct alias-huge-no-thinking openai/gpt-oss-120b deepseek-ai/DeepSeek-V4.1-Flash; do run moderator $m; done
for m in meta-llama/Llama-3.3-70B-Instruct openai/gpt-oss-120b google/gemma-4-26B-A4B-it Qwen/Qwen3.8-27B; do run agent $m; done
wait
echo ALL_DONE
