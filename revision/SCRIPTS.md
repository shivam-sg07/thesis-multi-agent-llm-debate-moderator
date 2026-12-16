# Additional analyses

These scripts produce the robustness analyses, the extra conditions and the hand checks reported in the thesis (Sections 5.10–5.11 and 6.6). Every script is run from the repository root with the project venv, for example `venv/bin/python revision/scripts/<script>.py`, and writes to `revision/results/`. The scripts that call models are resume-aware.

| Script | What it does | Output |
|---|---|---|
| `rescore.py` | Re-scores the main experiment with a given judge (`--judge`) and task: `fc` (factual consistency, per check), `fc_nomod` (moderator turns hidden), `fallacy`, `eng` (engagement, per check), `turns_full` / `rounds_full` | `results/<task>__<judge>.jsonl` |
| `run_b5_flagall.py` | Runs the flag-only condition B5 (15 debates, Llama) | `runs/revision_b5_flagall.json` |
| `exp_party_swap.py` | Moderator diagnosis with party names as written, swapped, or hidden | `results/party_swap/` |
| `exp_wrong_flags.py`, `exp_wrong_flags_topup.py` | Deliberately wrong flags on correct claims; replays the repair cycle | `results/wrong_flags/` |
| `exp_leftright.py` | Left–right positions (Le Mens & Gallego), raters Gemma-4-26B and GLM-5.3 | `results/leftright.json(l)` |
| `build_blind_study.py`, `analyze_blind.py` | Blind cross-condition study: item sampling and analysis | `results/blind_study/` |
| `source_check_sample.py`, `analyze_source_check.py`, `citation_specificity.py` | Cited-source sample and hand check | `results/source_check/`, `results/citation_specificity.json` |
| `analyze_source_check_60.py` | 60-source check (15 per condition): existence and support of cited sources, by condition and agent model | `results/source_check/source_check_results_60.json` |
| `analyze_fallacy_judges.py` | Fallacy re-scores by Qwen3.8-27B, Gemma-4-26B and DeepSeek-V4.1-Flash: debate-level tests with Holm, agreement with the main judge | `results/fallacy_judges.json` |
| `ch6_analyses.py`, `analyze_repair_handcheck.py`, `repair_label_audit.py` | Repair hand check (sample and agreement) and repair-label audit | `results/repair_handcheck/`, `results/repair_label_audit.json` |
| `ch5_analyses.py`, `offline_analyses.py` | Length control, shuffled-judge baseline, cherry-picking, paired tests and mixed models, κ / PABAK, model and moderator splits, power, anchoring, hold-out | `results/ch5_analyses.json`, `results/offline.json` |
| `eng_checks.py` | Engagement depth without the moderator-only check | `results/eng_checks.json` |
| `challenge_audit.py` | Challenge detection on generic words; speaking shares | `results/challenge_audit.json` |
| `fc_judge_drivers.py` | Why the factual-consistency judges disagree | printed |
| `analyze_revision.py` | Collects the results above into one summary | `results/summary.json` |

`run_blind_study.sh` starts the annotation app in blind mode for the cross-condition study. Its ratings are stored anonymised in `results/blind_study/turn_annotations_anon.csv`.
