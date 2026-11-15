"""
thesis/scripts/write_model_selection.py

Writes thesis/chapters/04b_model_selection.tex (Section "Model Selection")
from thesis/data/model_comparison/summary.json, so the tables always match
the benchmark data. Run after summarize_model_comparison.py.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S = json.load(open(ROOT / "thesis/data/model_comparison/summary.json"))
NAME = {
    "meta-llama/Llama-3.3-70B-Instruct": "Llama-3.3-70B-Instruct",
    "openai/gpt-oss-120b": "gpt-oss-120b",
    "deepseek-ai/DeepSeek-V4.1-Flash": "DeepSeek-V4.1-Flash",
    "Qwen/Qwen3.8-27B": "Qwen3.8-27B",
    "google/gemma-4-26B-A4B-it": "Gemma-4-26B",
    "alias-huge-no-thinking": "\\texttt{alias-huge-no-thinking}",
}
CHOSEN = {"agent": ["meta-llama/Llama-3.3-70B-Instruct", "openai/gpt-oss-120b"],
          "moderator": ["meta-llama/Llama-3.3-70B-Instruct", "alias-huge-no-thinking"],
          "judge": ["meta-llama/Llama-3.3-70B-Instruct"]}


def nm(m, role):
    n = NAME.get(m, m)
    return f"\\textbf{{{n}}}" if m in CHOSEN[role] else n


def f(x, d=1, pct=False):
    if x is None:
        return "--"
    return (f"{x:.{d}f}" + ("\\%" if pct else ""))


def n_note(r, full):
    return "" if r["n"] >= full else f"$^{{a}}$"


j, mo, ag = S["judge"], S["moderator"], S["agent"]
order = lambda d: sorted(d, key=lambda m: list(NAME).index(m) if m in NAME else 99)

judge_rows = "\n".join(
    f"{nm(m, 'judge')}{n_note(r, 30)} & {r['n']} & {f(r['aq_within1'], 1, True)} & {f(r['aq_rho'], 2)} & "
    f"{f(r['fg_within1'], 1, True)} & {f(r['fg_rho'], 2)} & {f(r['fallacy_agree'], 0, True)} & {f(r['sec_per_call'])} & {r['fail_total']} \\\\"
    for m, r in ((m, j[m]) for m in order(j)))
mod_rows = "\n".join(
    f"{nm(m, 'moderator')}{n_note(r, 30)} & {r['n']} & {f(r['unsupported_rate'], 0, True)} & {f(r['unsupported_agree'], 0, True)} & "
    f"{f(r['unsupported_kappa'], 2)} & {f(r['fallacy_agree'], 0, True)} & {f(r['sec_median'])} & {r['empty_retries']} \\\\"
    for m, r in ((m, mo[m]) for m in order(mo)))
agent_rows = "\n".join(
    f"{nm(m, 'agent')}{n_note(r, 28)} & {r['n']} & {f(r['sec_median'])} & {int(r['words_mean'])} & {int(r['in_word_range'])}\\% & "
    f"{f(r['aq'], 2)} & {f(r['fg'], 2)} & {f(r['fallacies'], 2)} \\\\"
    for m, r in ((m, ag[m]) for m in order(ag)))
partial = any(r["n"] < 30 for r in list(j.values()) + list(mo.values())) or any(r["n"] < 28 for r in ag.values())
note = (" $^{a}$ Run stopped early by endpoint rate limits; values are over the items completed." if partial else "")

tex = rf"""\section{{Model Selection}}
\label{{sec:model-selection}}

The three roles in the system make different demands on a model. A debater has to write fluent, well-sourced and correctly sized arguments in a persona, many times per debate. The moderator has to make reliable yes/no decisions about other agents' turns, quickly, because it runs after every turn. The judge has to agree with people. The models were therefore selected separately for each role, in a benchmark built on this thesis' own human-annotated material: the 30 debate turns of the turn-level annotation study (Section~\ref{{sec:human}}), for which human ratings of argument quality and factual grounding and human decisions on fallacies and unsupported claims are available. Every candidate was served by the same ScaDS.AI endpoint as the experiments and used the production prompts unchanged.

The selection happened in two steps. Before the main experiment, short timed probes with three realistic calls per model compared candidates for speed and output quality. They showed that gpt-oss-120b was then the fastest debater (about 1.5\,s per turn against 2.6\,s for Llama-3.3-70B-Instruct and 4.2\,s for Gemma-4-26B), and that \texttt{{alias-huge-no-thinking}} and Llama-3.3-70B-Instruct were the fastest moderators with identical decisions, while Qwen3.8-27B took about 19\,s per diagnosis and DeepSeek-V4.1-Flash returned empty answers. The benchmark described here then tested every role systematically against the human annotations.

\paragraph{{Judge.}} Each candidate re-scored the 30 annotated turns with the rubric and the fallacy check of Section~\ref{{sec:judge}}, and its scores were compared with the human ratings. Table~\ref{{tab:sel-judge}} shows the results. Llama-3.3-70B-Instruct agrees most closely with the annotators on argument quality and has by far the strongest correlation with them on factual grounding. It is also the fastest candidate and the only one besides gpt-oss-120b that returned a valid verdict on every call; DeepSeek-V4.1-Flash and Qwen3.8-27B failed on 19 and 7 calls. This is why Llama-3.3-70B-Instruct was fixed as the judge for all experiments.

\begin{{table}}[htbp]
\centering
\caption{{Judge candidates on the 30 human-annotated turns. ``Within 1'' is the share of human ratings within one point of the candidate's score; \textit{{ρ}} is the Spearman correlation with the mean human rating; fallacy agreement compares the presence of a fallacy with the human majority. Selected model in bold.}}
\label{{tab:sel-judge}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}lcccccccc@{{}}}}
\toprule
 & & \multicolumn{{2}}{{c}}{{Argument quality}} & \multicolumn{{2}}{{c}}{{Factual grounding}} & Fallacy & s per & Failed \\
Candidate & Turns & within 1 & \textit{{ρ}} & within 1 & \textit{{ρ}} & agreement & call & calls \\
\midrule
{judge_rows}
\bottomrule
\end{{tabular}}
\par\smallskip{{\scriptsize{note}}}
\end{{table}}

\paragraph{{Moderator.}} Each candidate ran the moderator's turn diagnosis (Section~\ref{{sec:diagnosis}}) on the same turns, with the preceding turns as context, and its decisions were compared with the human majority (Table~\ref{{tab:sel-mod}}). Llama-3.3-70B-Instruct flags unsupported claims at a rate close to the annotators' and agrees with them best, and it is the fastest candidate, which matters for a check that runs after every turn. It flags fallacies more often than the annotators did on these turns, which errs on the side of strictness. DeepSeek-V4.1-Flash was nine times slower and needed 28 retries because of empty answers, and gpt-oss-120b was four times slower without agreeing better. \texttt{{alias-huge-no-thinking}}, a fast ScaDS.AI alias model, was kept as the second moderator in the main experiment to vary the moderator model. On these turns it raised few unsupported-claim flags, but in the real debates it flagged a similar share of turns overall (28\% against 24\% for Llama), mostly through its other checks, and the B4 debates moderated by Llama reached the lowest fallacy rate of the experiment (0.15 per turn).

\begin{{table}}[htbp]
\centering
\caption{{Moderator candidates on the 30 human-annotated turns. The human majority flagged {f(mo[order(mo)[0]]['human_unsupported_rate'], 0, True)} of the turns as unsupported. Agreement and Cohen's \textit{{κ}} compare the candidate's decision with the human majority. Models used in the main experiment in bold.}}
\label{{tab:sel-mod}}
\footnotesize
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
 & & \multicolumn{{3}}{{c}}{{Unsupported claim}} & Fallacy & Median & Empty \\
Candidate & Turns & flag rate & agreement & \textit{{κ}} & agreement & s & retries \\
\midrule
{mod_rows}
\bottomrule
\end{{tabular}}
\par\smallskip{{\scriptsize{note}}}
\end{{table}}

\paragraph{{Debater.}} Each candidate wrote the next turn for the 28 non-opening contexts of the annotated debates, with the same persona, debate question and rules as in B2--B4, and the fixed judge scored every generated turn (Table~\ref{{tab:sel-agent}}). Llama-3.3-70B-Instruct writes well-grounded turns, keeps to the 80--120 word limit most reliably and is fast. gpt-oss-120b writes strong, well-sourced arguments, but its speed depends heavily on the load of the shared endpoint: about 1.5\,s per turn in the earlier probe, over a minute during this benchmark, when it also tended to run over the word limit. Both were used as debaters, drawn at random per debate in the main experiment, so that the results do not hinge on a single model. Gemma-4-26B was fast but produced the weakest factual grounding. Qwen3.8-27B wrote the highest-scoring turns of all candidates, at roughly three times Llama's latency; since a debate needs around a hundred agent turns, it was not used in the main experiment, but it is a strong candidate for future runs. That the Llama judge rated Qwen's and gpt-oss's turns above Llama's own also speaks against a judge that simply prefers its own model's text.

\begin{{table}}[htbp]
\centering
\caption{{Debater candidates on 28 debate contexts, scored by the fixed judge. ``In range'' is the share of turns within the 80--120 word limit. Models used in the main experiment in bold.}}
\label{{tab:sel-agent}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
Candidate & Turns & Median s & Words & In range & Arg.\ qual. & Fact.\ ground. & Fallacies \\
\midrule
{agent_rows}
\bottomrule
\end{{tabular}}
\par\smallskip{{\scriptsize{note}}}
\end{{table}}

An earlier trial with the reasoning model GLM-5.2 was abandoned for all roles: in a timed probe it spent its entire output budget of 900 tokens, about 114 seconds, on hidden reasoning and returned no visible text. Open-weight models served on the university's own infrastructure were preferred throughout, so that every experiment can be repeated without commercial \acs{{api}}s and without debate data leaving that infrastructure.
"""
open(ROOT / "thesis/chapters/04b_model_selection.tex", "w").write(tex)
print("written; partial runs:", partial)
