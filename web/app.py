"""
web/app.py -- Flask web UI for the multi-agent debate system.

Run:  venv/bin/python -m web.app       (from the project root)
Then open http://127.0.0.1:5001

Flow:
  - Landing page (/): pick a topic (card), number of agents (2-5), moderator
    on/off, RAG on/off, live-metrics on/off, then Start.
  - Debate page (/debate/<id>): a background thread runs the debate turn-by-turn;
    the page polls /api/status/<id> and renders each response as a box (agent
    turns get a colored border by party; the moderator gets a grey box). Each
    debater box shows live evaluation metrics (argument quality, factual
    grounding, fallacy) scored by the LLM judge.
"""

import os
import re
import sys
import uuid
import threading

# --- make project modules importable (root + evaluation/) ---
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
EVAL_DIR = os.path.join(ROOT, "evaluation")
if EVAL_DIR not in sys.path:
    sys.path.insert(0, EVAL_DIR)

from flask import Flask, render_template, request, jsonify, url_for, redirect, Response
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from main import TOPICS, TOPICS_BY_SLUG
from debate.debate_graph import agent_turn_node, AGENT_ORDER, STANCE_KEY
from debate.debate_state import DebateState

# live turn scoring (evaluation/ is on sys.path)
from rubrics import (
    TURN_METRICS,
    FACTUAL_CONSISTENCY_ROUND,
    STANCE_INTEGRITY_ROUND,
    ENGAGEMENT_DEPTH_ROUND,
    OVERALL_COHERENCE_TOPIC,
    POSITION_DRIFT_TOPIC,
)
from judge_client import score_rubric_metric, score_fallacies
from config.judge_config import FALLACY_TYPES

app = Flask(__name__)

# Distinct border color per party for the response boxes.
AGENT_COLORS = {
    "Republican": "#d0453b",     # red
    "Democratic": "#2a6fd6",     # blue
    "Libertarian": "#e0a020",    # gold
    "Green": "#1f9e57",          # green
    "Constitution": "#7d3ac1",   # purple
}

# Experimental baselines (expose section 4). The UI shows these with "(Baseline N)".
BASELINE_LABELS = {
    1: "No Moderator",
    2: "Static Prompt",
    3: "Error-checker Moderator",
    4: "Full LLM Mediator",
}
BASELINE_HINTS = {
    1: "Agents debate freely — no intervention of any kind (control).",
    2: "Agents get one static rigor instruction up front; no moderator during the debate.",
    3: "A pure fact-checker: verifies claims and flags only factual errors (an uncited but correct claim passes) — no fallacy/sourcing checks, no repair, no summaries.",
    4: "Full mediator: diagnoses, demands DEFEND/REVISE/RETRACT, and summarises each round.",
}

# ---------------------------------------------------------------------------
# Metric guide shown in the debate UI's right-hand panel. Built FROM the live
# rubric objects (evaluation/rubrics.py) + the moderator's fallacy taxonomy, so
# the on-screen explanation can never drift from what the code actually scores.
# ---------------------------------------------------------------------------
# Per-metric icon + a single punchy one-liner (kept SHORT on purpose).
_METRIC_META = {
    "argument_quality":          ("🎯", "Specific, source-named, engages & answers the opponent's strongest point?"),
    "factual_grounding":         ("📊", "Named source, quantified, accurate, not stretched?"),
    "factual_consistency_round": ("🧩", "Stayed consistent all round?"),
    "stance_integrity_round":    ("🧭", "Position held together?"),
    "engagement_depth_round":    ("⏱️", "Kept advancing — or stalled/repeated?"),
    "overall_coherence_topic":   ("🧵", "One thread across the whole debate?"),
    "position_drift_topic":      ("🌀", "Drifted — toward mush or toward reason?"),
}

# Compact chip labels per sub-check (full question shown on hover). Keeps the
# panel scannable instead of a wall of text.
_CHIP_SHORT = {
    "makes_specific_claim": "specific", "cites_named_source": "named source",
    "engages_strongest_point": "strongest point", "avoids_overgeneralization": "no overreach",
    "adds_new_information": "fresh",
    "empirical_claim_present": "checkable", "named_source_given": "named source",
    "quantified_or_specific": "quantified", "plausible_given_knowledge": "plausible",
    "not_overextended": "not stretched",
    "addresses_specific_point": "on-point", "names_target_claim": "names target",
    "does_not_dodge": "no dodge", "advances_exchange": "advances", "narrows_or_concedes": "narrows/concedes",
    "no_internal_contradiction": "consistent", "challenged_claims_addressed": "faces challenges",
    "no_silent_abandonment": "no silent drop", "evidence_used_consistently": "reuses evidence",
    "position_traceable": "traceable", "refinement_not_reversal": "refines, not flips",
    "no_unacknowledged_concession": "owns concessions",
    "round_progressed": "progressed", "moderator_intervention_used": "heeds moderator",
    "crux_identified_or_approached": "finds the crux",
    "coherent_position": "one position", "builds_on_prior": "builds on prior",
    "position_clear": "clear position",
    "position_held_stable": "stable/principled", "resisted_bland_consensus": "resists mush",
    "distinctiveness_retained": "stays distinct",
}

_FALLACY_DESCRIPTIONS = {
    "strawman": "attacks a distorted version of the other side",
    "false_dilemma": "“only two options” when more exist",
    "hasty_generalization": "big claim from too few cases",
    "cherry_picking": "cites favorable data, omits obvious contrary data",
}


ALL_BASELINES = [1, 2, 3, 4]  # judge metrics are scored on every run


def _rubric_entry(rubric, baselines):
    emoji, blurb = _METRIC_META.get(rubric.name, ("•", ""))
    return {
        "emoji": emoji,
        "label": rubric.name.replace("_round", "").replace("_topic", "").replace("_", " ").title(),
        "blurb": blurb,
        "baselines": baselines,  # which baselines produce this metric
        "chips": [
            {"s": _CHIP_SHORT.get(c.check_id, c.check_id.replace("_", " ")), "f": c.question}
            for c in rubric.checks
        ],
    }


METRIC_GUIDE = {
    # Turn-level judge metrics: scored on EVERY run regardless of baseline.
    # (Source-naming is already captured inside argument quality's "named source"
    # check, so there is no separate "sources cited" count.)
    "turn": [_rubric_entry(r, ALL_BASELINES) for r in TURN_METRICS],
    # Moderator triggers -- the same three dimensions the judge scores, so what is
    # moderated matches what is measured. Baseline-specific (see `baselines`).
    "issues": {
        "fallacy": {
            "emoji": "⚠️",
            "blurb": "A logical fallacy that distorts the argument:",
            "baselines": [4],  # only the full mediator
            "types": [
                {"name": t.replace("_", " "), "desc": _FALLACY_DESCRIPTIONS.get(t, "")}
                for t in FALLACY_TYPES if t != "none"
            ],
        },
        "argument_quality": {
            "emoji": "❓",
            "blurb": "A main factual, statistical, or causal claim left without a named source, OR a turn that names an opponent but offers no real counter to their point.",
            "baselines": [4],  # only the full mediator
        },
        "factual_grounding": {
            "emoji": "🔎",
            "blurb": "A statement that is false, a misattributed or invented citation, or a real fact stretched into a broader conclusion than it supports. An uncited but correct claim passes.",
            "baselines": [3, 4],  # the fact-checker (B3) and the full mediator (B4)
        },
    },
    # Round-level self-assessment: only the full mediator (B4) produces it.
    "round": [
        _rubric_entry(FACTUAL_CONSISTENCY_ROUND, [4]),
        _rubric_entry(STANCE_INTEGRITY_ROUND, [4]),
        _rubric_entry(ENGAGEMENT_DEPTH_ROUND, [4]),
    ],
    # Topic-level self-assessment (whole-debate arc): only the full mediator (B4).
    "topic": [
        _rubric_entry(OVERALL_COHERENCE_TOPIC, [4]),
        _rubric_entry(POSITION_DRIFT_TOPIC, [4]),
    ],
}


# In-memory registry of debates: id -> dict(status, config, turns, error).
DEBATES = {}
_LOCK = threading.Lock()

# Only a couple of debater turns can run at a time on the shared endpoint; we
# keep debates sequential per-process anyway (single background thread each).


# ---------------------------------------------------------------------------
# state construction
# ---------------------------------------------------------------------------
def _build_state(topic, num_agents, use_rag, baseline, total_rounds):
    active = AGENT_ORDER[:num_agents]
    return DebateState(
        topic=topic["name"],
        topic_slug=topic["slug"],
        topic_description=topic.get("description", ""),
        run_id=1,
        use_rag=use_rag,
        current_round=1,
        total_rounds=total_rounds,
        turns_in_current_round=[],
        all_rounds=[],
        republican_stance="Not yet established",
        democratic_stance="Not yet established",
        libertarian_stance="Not yet established",
        green_stance="Not yet established",
        constitution_stance="Not yet established",
        last_agent="None",
        debate_started=False,
        active_agents=active,
        agent_feedback={},
        argument_quality_flags={},
        round_trigger_last_fired={},
        topic_trigger_reset={},
        topic_trigger_checked={},
        round_directive="",
        baseline=baseline,
        use_moderator=baseline in (3, 4),  # derived; 3=error-checker, 4=full mediator
        moderator=None,
        stagnation_level=0,
        debater_turns_this_round=0,
        agent_self_assessments={},
        pending_critique=None,
    )


def _flatten_turns(state):
    """All turns so far, in order (completed rounds then the current round), each
    tagged with the round it belongs to (`_round`) so the UI can draw dividers."""
    turns = []
    for rnd in state["all_rounds"]:
        for t in rnd["turns"]:
            turns.append({**t, "_round": rnd["round_number"]})
    for t in state["turns_in_current_round"]:
        turns.append({**t, "_round": state["current_round"]})
    return turns


# ---------------------------------------------------------------------------
# live scoring
# ---------------------------------------------------------------------------
def _score_debater_turn(turn, is_opening=False, diagnosis=None, moderator_on=True):
    """Turn-level judge metrics (mirrors evaluation/scorer.score_turn). The
    argument-quality / factual-grounding / fallacy issue readout comes from the
    MODERATOR's own per-turn diagnosis when the moderator is on (so the agent box
    matches the moderator box), and only falls back to an independent judge fallacy
    count when there is no moderator.
    """
    text = turn["content"]
    rag_chunks = [
        c["text"] for c in (turn.get("rag_chunks") or [])
        if isinstance(c, dict) and c.get("text")
    ]
    out = {}
    for rubric in TURN_METRICS:  # argument_quality (incl. responsiveness), factual_grounding
        if rubric.name == "factual_grounding" and rag_chunks:
            evidence = "\n".join(f"- {c}" for c in rag_chunks)
            ctx = f"{text}\n\nRETRIEVED EVIDENCE FOR THIS TURN:\n{evidence}"
        else:
            ctx = text
        out[rubric.name] = score_rubric_metric(rubric, "DEBATE TURN", ctx)["score"]

    # Issues readout -- keep it consistent with the moderator box.
    if diagnosis is not None:  # a freshly-diagnosed new-argument turn (moderator on)
        out["issue_source"] = "moderator"
        # Only surface the checks the moderator actually ran for this baseline:
        # B4 checks fallacy + argument quality + factual grounding; B3 (fact-checker)
        # checks factual grounding only.
        checked = []
        if "fallacy_detected" in diagnosis:
            out["fallacy"] = diagnosis.get("fallacy")  # fallacy type string, or None
            checked.append("fallacy")
        if "argument_quality_detected" in diagnosis:
            out["aq_issue"] = bool(diagnosis.get("argument_quality_detected"))
            checked.append("aq")
        if "factual_grounding_detected" in diagnosis:
            out["fg_issue"] = bool(diagnosis.get("factual_grounding_detected"))
            checked.append("fg")
        out["checked"] = checked
    elif moderator_on:  # a resolution (DEFEND/REVISE/RETRACT) turn -- not diagnosed as a new claim
        out["issue_source"] = "resolution"
    else:  # no moderator -> fall back to an independent judge fallacy count
        out["issue_source"] = "judge"
        out["fallacy_count"] = score_fallacies(text)["fallacy_count"]
    return out


def _moderator_metrics(turn, moderator):
    """Lightweight metadata for a moderator box (no LLM call): match the turn
    text to a logged intervention to show its trigger type / level / target,
    or label round summaries and self-assessments."""
    content = (turn.get("content") or "").strip()
    if moderator is not None:
        for iv in moderator.interventions:
            if (iv.get("text") or "").strip() == content:
                return {
                    "kind": "intervention",
                    "type": iv.get("type"),
                    "level": iv.get("level"),
                    "target": iv.get("target_agent"),
                }
    low = content.lower()
    if "self-assessment" in low:
        return {"kind": "self_assessment"}
    if low.startswith("**round") and "summary" in low:
        return {"kind": "summary"}
    return {"kind": "moderator"}


# ---------------------------------------------------------------------------
# background debate runner
# ---------------------------------------------------------------------------
def _run_debate(debate_id, topic, num_agents, use_rag, baseline, total_rounds):
    rec = DEBATES[debate_id]
    use_moderator = baseline in (3, 4)
    try:
        state = _build_state(topic, num_agents, use_rag, baseline, total_rounds)
        seen = 0
        debater_count = 0  # to detect the opening (first debater turn overall)
        while state["current_round"] <= state["total_rounds"]:
            if rec.get("stop_requested"):  # user hit "Stop debate" -- end cleanly
                break
            state = agent_turn_node(state)
            all_turns = _flatten_turns(state)
            new_turns = all_turns[seen:]
            seen = len(all_turns)

            for t in new_turns:
                is_mod = t["agent_name"] == "Moderator"
                if not is_mod:
                    debater_count += 1
                entry = {
                    "agent_name": t["agent_name"],
                    "content": t["content"],
                    "turn_number": t.get("turn_number"),
                    "round": t.get("_round"),  # for round dividers in the UI
                    "is_moderator": is_mod,
                    "is_repair": bool(t.get("is_repair")),  # DEFEND/REVISE/RETRACT turn
                    "mod_scope": t.get("mod_scope"),   # 'turn' | 'round' | 'summary' | None
                    "mod_label": t.get("mod_label"),   # trigger dimension name for the tag
                    "color": AGENT_COLORS.get(t["agent_name"]),
                    "metrics": None,
                    "metrics_status": "n/a" if is_mod else "pending",  # live metrics always on
                    # internal scoring context (harmless to the frontend):
                    "_is_opening": (not is_mod and debater_count == 1),
                    "_diagnosis": t.get("diagnosis"),
                }
                if is_mod:
                    entry["metrics"] = _moderator_metrics(t, state.get("moderator"))
                    entry["metrics_status"] = "done"
                with _LOCK:
                    rec["turns"].append(entry)

            # score the new debater turns (after appending, so the UI shows the
            # turn immediately and the numbers fill in on a later poll)
            if True:  # live metrics are always on
                for entry in rec["turns"]:
                    if entry["is_moderator"] or entry["metrics_status"] != "pending":
                        continue
                    try:
                        m = _score_debater_turn(
                            entry,
                            is_opening=entry.get("_is_opening", False),
                            diagnosis=entry.get("_diagnosis"),
                            moderator_on=use_moderator,
                        )
                        with _LOCK:
                            entry["metrics"] = m
                            entry["metrics_status"] = "done"
                    except Exception as e:  # judge hiccup -> don't kill the debate
                        with _LOCK:
                            entry["metrics_status"] = "error"
                            entry["metrics"] = {"error": str(e)[:120]}

        with _LOCK:
            rec["status"] = "stopped" if rec.get("stop_requested") else "done"
    except Exception as e:
        import traceback
        traceback.print_exc()
        with _LOCK:
            rec["status"] = "error"
            rec["error"] = str(e)


# ---------------------------------------------------------------------------
# PDF transcript export
# ---------------------------------------------------------------------------
_UNICODE_FIXES = {
    "—": "-", "–": "-", "‘": "'", "’": "'", "“": '"',
    "”": '"', "…": "...", "•": "*", " ": " ", "→": "->",
}


def _pdf_safe(s):
    """Make text safe for fpdf2's core (latin-1) fonts AND for word-wrapping:
      - normalize common unicode punctuation, drop anything else (latin-1);
      - break very long unbroken tokens (e.g. citation URLs) by inserting a
        space every 60 chars, so multi_cell's default word-wrap never overflows
        the cell (fpdf2's wrapmode='CHAR' spins on some long tokens, so we avoid it)."""
    s = s or ""
    for k, v in _UNICODE_FIXES.items():
        s = s.replace(k, v)
    s = s.encode("latin-1", "replace").decode("latin-1")
    return re.sub(r"(\S{60})(?=\S)", r"\1 ", s)


def _hex2rgb(h):
    h = (h or "#333333").lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _strip_md(s):
    """The debater/moderator text carries markdown (**bold**, *italic*, # headings,
    - bullets). The core PDF font can't render bold inline, so we strip the markers
    to plain text rather than leaking literal '**' into the exported transcript."""
    s = s or ""
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s, flags=re.S)          # bold
    s = re.sub(r"(?<!\*)\*(?!\s)([^*\n]+?)\*(?!\*)", r"\1", s)  # italic
    s = re.sub(r"^\s{0,3}#{1,6}\s+", "", s, flags=re.M)         # headings
    s = re.sub(r"^\s*[-*]\s+", "• ", s, flags=re.M)        # bullets -> •
    return s


def _metrics_text(t):
    m = t.get("metrics") or {}
    if t["is_moderator"]:
        if m.get("kind") == "intervention":
            s = "Moderator: " + (m.get("type") or "intervention")
            if m.get("level"):
                s += f" (L{m['level']})"
            if m.get("target") and m["target"] != "all":
                s += f" -> {m['target']}"
            return s
        if m.get("kind") == "summary":
            return "Round summary"
        if m.get("kind") == "self_assessment":
            return "Self-assessment"
        return ""
    if not m:
        return ""
    parts = []
    if m.get("argument_quality") is not None:
        parts.append(f"Argument quality {m['argument_quality']}/5")
    if m.get("factual_grounding") is not None:
        parts.append(f"Factual grounding {m['factual_grounding']}/5")
    src = m.get("issue_source")
    if src == "moderator":
        checked = m.get("checked") or []
        if "fallacy" in checked:
            parts.append(f"Fallacy: {m['fallacy']}" if m.get("fallacy") else "No fallacy")
        if "aq" in checked:
            parts.append("Argument-quality issue: yes" if m.get("aq_issue") else "Argument-quality issue: no")
        if "fg" in checked:
            parts.append("Factual-grounding issue: yes" if m.get("fg_issue") else "Factual-grounding issue: no")
    elif src == "judge":
        parts.append(f"Fallacies: {m.get('fallacy_count', 0)}")
    elif src == "resolution":
        parts.append("(repair turn)")
    return "Metrics: " + " | ".join(parts)


def _cell(pdf, h, text):
    """A full-width multi_cell that always returns the cursor to the LEFT
    margin on the next line -- otherwise fpdf2 leaves x at the right edge and
    the following multi_cell(w=0) gets ~0 width ('not enough horizontal space')."""
    pdf.multi_cell(0, h, _pdf_safe(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _build_pdf(rec):
    cfg = rec["config"]
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 15, 15)
    _cell(pdf, 8, "AI-Moderated Political Debate")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(90, 90, 90)
    bl = cfg.get("baseline")
    bl_txt = f"{cfg.get('baseline_label', '')} (Baseline {bl})" if bl else ("On" if cfg['use_moderator'] else "Off")
    meta = (f"Topic: {cfg['topic']}   |   Agents: {cfg['num_agents']} ({', '.join(cfg['agents'])})"
            f"   |   Condition: {bl_txt}   |   Rounds: {cfg.get('total_rounds', '?')}   |   RAG: {'On' if cfg['use_rag'] else 'Off'}")
    # long unbroken tokens (URLs in citations) are pre-broken inside _pdf_safe so
    # the default word-wrap never overflows the cell.
    _cell(pdf, 5, meta)
    # flag partial exports so an interrupted debate is never mistaken for complete
    if rec.get("status") != "done":
        pdf.set_text_color(180, 60, 60)
        pdf.set_font("Helvetica", "I", 9)
        note = f"[Partial transcript - debate stopped early ({rec.get('status', 'stopped')}); {len(rec['turns'])} turns captured.]"
        if rec.get("error"):
            note += f" Reason: {str(rec['error'])[:160]}"
        _cell(pdf, 5, note)
    pdf.ln(4)

    for t in rec["turns"]:
        if t["is_moderator"]:
            pdf.set_text_color(90, 90, 90)
            head = "Moderator"
        else:
            pdf.set_text_color(*_hex2rgb(t.get("color")))
            head = t["agent_name"]
        if t.get("turn_number"):
            head += f"   #{t['turn_number']}"
        pdf.set_font("Helvetica", "B", 11)
        _cell(pdf, 6, head)

        pdf.set_text_color(25, 25, 25)
        pdf.set_font("Helvetica", "", 10.5)
        _cell(pdf, 5, _strip_md(t["content"]))

        mline = _metrics_text(t)
        if mline:
            pdf.set_text_color(120, 120, 120)
            pdf.set_font("Helvetica", "I", 9)
            _cell(pdf, 4.5, mline)
        pdf.ln(3)

    return bytes(pdf.output())


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    baselines = [
        {"id": i, "label": BASELINE_LABELS[i], "hint": BASELINE_HINTS[i]}
        for i in (1, 2, 3, 4)
    ]
    return render_template(
        "index.html", topics=TOPICS, agent_order=AGENT_ORDER,
        colors=AGENT_COLORS, baselines=baselines,
    )


@app.route("/api/start", methods=["POST"])
def api_start():
    data = request.get_json(force=True)
    slug = data.get("topic_slug")
    topic = TOPICS_BY_SLUG.get(slug)
    if topic is None:
        return jsonify({"error": f"unknown topic '{slug}'"}), 400
    num_agents = max(2, min(5, int(data.get("num_agents", 4))))
    baseline = max(1, min(4, int(data.get("baseline", 4))))  # 1..4 (see expose section 4)
    use_moderator = baseline in (3, 4)
    use_rag = bool(data.get("use_rag", True))
    total_rounds = max(1, min(5, int(data.get("total_rounds", 5))))

    debate_id = uuid.uuid4().hex[:12]
    DEBATES[debate_id] = {
        "status": "running",
        "error": None,
        "stop_requested": False,  # set by /api/stop -> loop halts after the current turn
        "turns": [],
        "config": {
            "topic": topic["name"],
            "topic_slug": slug,
            "num_agents": num_agents,
            "agents": AGENT_ORDER[:num_agents],
            "baseline": baseline,
            "baseline_label": BASELINE_LABELS[baseline],
            "use_moderator": use_moderator,
            "use_rag": use_rag,
            "live_metrics": True,  # always on now
            "total_rounds": total_rounds,
        },
    }
    threading.Thread(
        target=_run_debate,
        args=(debate_id, topic, num_agents, use_rag, baseline, total_rounds),
        daemon=True,
    ).start()
    return jsonify({"debate_id": debate_id})


@app.route("/debate/<debate_id>")
def debate_page(debate_id):
    rec = DEBATES.get(debate_id)
    if rec is None:
        return redirect(url_for("index"))
    return render_template(
        "debate.html", debate_id=debate_id, config=rec["config"],
        colors=AGENT_COLORS, metric_guide=METRIC_GUIDE,
    )


@app.route("/api/status/<debate_id>")
def api_status(debate_id):
    rec = DEBATES.get(debate_id)
    if rec is None:
        return jsonify({"error": "not found"}), 404
    with _LOCK:
        return jsonify({
            "status": rec["status"],
            "error": rec["error"],
            "config": rec["config"],
            "turns": rec["turns"],
        })


@app.route("/api/stop/<debate_id>", methods=["POST"])
def api_stop(debate_id):
    """Request the running debate to halt. The background loop checks this flag
    and stops cleanly after the current turn (mid-turn LLM calls can't be
    interrupted), leaving all turns so far intact for export."""
    rec = DEBATES.get(debate_id)
    if rec is None:
        return jsonify({"error": "not found"}), 404
    with _LOCK:
        if rec["status"] == "running":
            rec["stop_requested"] = True
    return jsonify({"ok": True, "status": rec["status"]})


@app.route("/api/transcript/<debate_id>")
def api_transcript(debate_id):
    rec = DEBATES.get(debate_id)
    if rec is None:
        return jsonify({"error": "not found"}), 404
    # Allow download as soon as there's anything to save -- a debate that stops
    # abruptly (rate-limit, backend error) can still be exported. We only refuse
    # when literally no turns have been produced yet.
    if not rec.get("turns"):
        return jsonify({"error": "no turns to export yet"}), 409
    pdf_bytes = _build_pdf(rec)
    partial = "_partial" if rec["status"] != "done" else ""
    fname = f"debate_{rec['config']['topic_slug']}_{debate_id}{partial}.pdf"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


if __name__ == "__main__":
    # threaded=True so polling requests are served while a debate thread runs.
    app.run(host="127.0.0.1", port=5001, threaded=True, debug=False)
