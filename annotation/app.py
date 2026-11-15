"""
annotation/app.py

A STANDALONE human-annotation web app, fully decoupled from the debate engine.
Purpose: collect human scores for every debater turn / moderator turn / round,
mirroring the exact metrics the LLM-as-judge produces, so human vs. AI scores can
be compared. Each turn shows the AI judge's score next to the human input.

It reads a swappable transcript file (`data/sample_transcript.json`). To use a
real debate later, generate a JSON in the SAME schema and drop it in (or point
TRANSCRIPT_PATH at it) -- no code change needed. See annotation/README.md.

Run:  python -m annotation.app      (or: python annotation/app.py)
Port: 5002  (the debate UI uses 5001, so both can run at once)
"""

import csv
import io
import json
import os
import threading
import uuid
import zipfile
from datetime import datetime

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from sqlalchemy import (
    Column,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    insert,
    select,
    update,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRANSCRIPT_PATH = os.environ.get("TRANSCRIPT_PATH") or os.path.join(DATA_DIR, "sample_transcript.json")
# BLIND_MODE=1 hides the AI-judge score chips (blind cross-condition study; see revision/).
BLIND_MODE = os.environ.get("BLIND_MODE", "").strip() == "1"

# Token that gates /admin/export. MUST be set in production (empty => endpoint
# refuses every request, so annotator data can never be downloaded anonymously).
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "").strip()

# CSV_DIR=<folder>: additionally append every saved annotation row to
# <folder>/<table>.csv (e.g. turn_annotations.csv). For local studies without a
# hosted database. Unset -> behaviour unchanged.
CSV_DIR = (os.environ.get("CSV_DIR") or "").strip()
if CSV_DIR:
    os.makedirs(CSV_DIR, exist_ok=True)

app = Flask(__name__)
# Session just holds the annotator's profile + a per-session id. Override in prod.
app.secret_key = os.environ.get("ANNOTATION_SECRET", "dev-annotation-secret-change-me")

# All annotations + resume state live in a real database now (durable across
# deploys/restarts, which a CSV on an ephemeral host is not). Locally this is a
# SQLite file; in production DATABASE_URL points at Postgres (Supabase). One
# lock serialises writes -- the study is low-volume, so correctness > throughput.
_db_lock = threading.Lock()


def _db_url() -> str:
    url = (os.environ.get("DATABASE_URL") or "").strip()
    if not url:
        os.makedirs(DATA_DIR, exist_ok=True)
        return "sqlite:///" + os.path.join(DATA_DIR, "annotations.db")
    # SQLAlchemy 2.x needs the psycopg2 driver spelled out; Supabase/Heroku hand
    # out "postgres://" or "postgresql://" which we normalise here.
    if url.startswith("postgres://"):
        url = "postgresql+psycopg2://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]
    return url


_URL = _db_url()
_engine = create_engine(
    _URL,
    pool_pre_ping=True,
    future=True,
    connect_args={"check_same_thread": False} if _URL.startswith("sqlite") else {},
)


# ---------------------------------------------------------------------------
# resume-by-name progress store: lets an annotator pause and continue later by
# just re-entering their name. Keyed by lowercased name -> {annotator, session_id,
# completed_index}. completed_index = the highest item index already saved; the
# wizard resumes at completed_index + 1.
# ---------------------------------------------------------------------------
def _progress_key(name: str) -> str:
    return (name or "").strip().lower()


def _get_progress(name: str):
    """The resume record {annotator, session_id, completed_index} for a name, or None."""
    key = _progress_key(name)
    if not key:
        return None
    with _engine.connect() as conn:
        row = conn.execute(
            select(PROGRESS_TBL.c.data).where(PROGRESS_TBL.c.name_key == key)
        ).fetchone()
    return json.loads(row[0]) if row else None


def _upsert_progress(annotator: dict, session_id: str, completed_index=None) -> None:
    """Create or update a name's record. completed_index is only ever advanced,
    never moved backwards, so re-registering never loses prior progress."""
    key = _progress_key(annotator.get("name", ""))
    if not key:
        return
    rec = _get_progress(key) or {}
    rec["annotator"] = annotator
    rec["session_id"] = session_id
    if completed_index is not None:
        rec["completed_index"] = max(int(completed_index), rec.get("completed_index", -1))
    else:
        rec.setdefault("completed_index", -1)
    payload = json.dumps(rec, ensure_ascii=False)
    with _db_lock, _engine.begin() as conn:
        exists = conn.execute(
            select(PROGRESS_TBL.c.name_key).where(PROGRESS_TBL.c.name_key == key)
        ).fetchone()
        if exists:
            conn.execute(update(PROGRESS_TBL).where(PROGRESS_TBL.c.name_key == key).values(data=payload))
        else:
            conn.execute(insert(PROGRESS_TBL).values(name_key=key, data=payload))


def _mark_completed(item_index) -> None:
    """After a successful save, remember how far this annotator has got."""
    if item_index is None or "annotator" not in session:
        return
    _upsert_progress(session["annotator"], session.get("session_id", ""), item_index)

# Annotator profile fields collected on the landing page (kept in session and
# stamped onto every saved row so each annotation is attributable).
ANNOTATOR_FIELDS = [
    "name", "age", "nationality", "status", "expertise",
    "us_familiarity", "english", "leaning",
]

# Data-driven metric config the frontend renders from -- change here to add/rename
# a metric and the UI + CSV follow. Mirrors evaluation/rubrics.py.
CONFIG = {
    "turn_metrics": [
        {"key": "argument_quality", "label": "Argument quality",
         "help": "Specific, falsifiable claim that names a real source (not 'studies show'), engages the opponent's STRONGEST point, avoids overgeneralizing, and adds something new."},
        {"key": "factual_grounding", "label": "Factual grounding",
         "help": "A checkable claim tied to a NAMED source, and quantified/specific (a number, date, or named study) — plausible and not overstated."},
        {"key": "responsiveness", "label": "Responsiveness",
         "help": "Names/quotes the opponent's specific claim, doesn't dodge the strongest part, advances the exchange, and narrows or concedes a sub-point where warranted.",
         "opening_na": True},
    ],
    "turn_fallacy": {
        "key": "fallacy", "label": "Fallacy",
        "help": "Is there a clear logical fallacy that materially distorts the argument? Answer No, or Yes and pick the type.",
        # the shared 4-fallacy taxonomy; shown only after the annotator answers "Yes".
        # "not_sure" is added by the UI. "no fallacy" is stored as "none".
        "types": ["strawman", "false_dilemma", "hasty_generalization", "cherry_picking"],
        # short definition + example shown in an (i) tooltip next to each type
        "info": {
            "strawman": {
                "def": "Misrepresents the opponent's position to attack an easier version of it.",
                "ex": "“You want completely open borders” — when they only proposed expanding legal visas.",
            },
            "false_dilemma": {
                "def": "Presents only two options when more actually exist.",
                "ex": "“Either we deport everyone, or we have total chaos.”",
            },
            "hasty_generalization": {
                "def": "Draws a broad conclusion from too few or unrepresentative cases.",
                "ex": "“One subsidy program failed, so all clean-energy subsidies fail.”",
            },
            "cherry_picking": {
                "def": "Cites only the favorable data while ignoring obvious contrary evidence.",
                "ex": "Quotes a strong jobs figure but omits the well-known cost estimate everyone cites.",
            },
        },
    },
    "turn_unsupported": {
        "key": "unsupported_claim", "label": "Unsupported claim",
        "help": "Is a specific factual / statistical / causal claim asserted with NO source?",
    },
    # per-turn moderator intervention: a single yes/no correctness judgement
    "moderator_turn": {
        "key": "correct", "label": "Do you find the moderator's intervention correct?",
        "help": "Given what the agent actually said, was flagging it (and the way it was flagged) the right call?",
    },
    "round_metrics": [
        {"key": "stance_integrity", "label": "Stance integrity",
         "help": "Is the agent's position traceable across the round, with shifts being refinements (not quiet concessions)?"},
        {"key": "overall_coherence", "label": "Overall coherence",
         "help": "Consistent core position, contradictions resolved, arguments build cumulatively."},
        {"key": "position_drift", "label": "Position drift",
         "help": "Is there a detectable shift? Note if it drifts toward a bland centrist take vs. staying distinct. (Diagnostic, not 'higher = better'.)"},
    ],
    # rating the MODERATOR's round-end work (its round summary + self-assessment)
    "moderator_round_metrics": [
        {"key": "accurate", "label": "Accurate & fair summary?",
         "help": "Did the moderator's round summary correctly and fairly capture what each side argued and the real unresolved point?"},
        {"key": "neutral", "label": "Neutrality",
         "help": "Did the moderator stay unbiased toward every side in its summary and scoring?"},
        {"key": "useful", "label": "Clear & useful?",
         "help": "Was the round-end intervention clear, and did it give useful direction for the next round (or a fair closing)?"},
    ],
}

TURN_COLUMNS = [
    "timestamp", "session_id",
    "annotator_name", "annotator_age", "annotator_nationality", "annotator_status",
    "annotator_expertise", "annotator_us_familiarity", "annotator_english", "annotator_leaning",
    "debate_id", "topic", "round", "turn_number", "agent_name", "is_opening",
    "h_argument_quality", "h_factual_grounding", "h_responsiveness", "h_fallacy", "h_unsupported_claim",
    "h_turn_comment",
    "llm_argument_quality", "llm_factual_grounding", "llm_responsiveness", "llm_fallacy", "llm_unsupported_claim",
    "mod_present", "mod_turn_number", "mod_llm_tag",
    "h_mod_correct", "h_mod_comment",
]

ROUND_COLUMNS = [
    "timestamp", "session_id",
    "annotator_name", "annotator_age", "annotator_nationality", "annotator_status",
    "annotator_expertise", "annotator_us_familiarity", "annotator_english", "annotator_leaning",
    "debate_id", "topic", "round", "agent_name",
    "h_stance_integrity", "h_overall_coherence", "h_position_drift", "h_round_comment",
    "llm_stance_integrity", "llm_overall_coherence", "llm_position_drift",
]

ROUND_MOD_COLUMNS = [
    "timestamp", "session_id",
    "annotator_name", "annotator_age", "annotator_nationality", "annotator_status",
    "annotator_expertise", "annotator_us_familiarity", "annotator_english", "annotator_leaning",
    "debate_id", "topic", "round", "mod_turn_numbers",
    "h_mod_accurate", "h_mod_neutral", "h_mod_useful", "h_mod_comment",
]

FINAL_COLUMNS = [
    "timestamp", "session_id",
    "annotator_name", "annotator_age", "annotator_nationality", "annotator_status",
    "annotator_expertise", "annotator_us_familiarity", "annotator_english", "annotator_leaning",
    "debate_id", "mcq_choice", "mcq_label", "mcq_comment",
]

# ---------------------------------------------------------------------------
# database schema -- one table per CSV, columns identical to the *_COLUMNS lists
# (everything stored as text; the CSV export reproduces the exact old files).
# Table order is used by the /admin/export zip.
# ---------------------------------------------------------------------------
_metadata = MetaData()


# Blind cross-condition study: rate only the dimensions the experiment's judge
# scores (responsiveness is folded into argument quality there), so the
# responsiveness question is not shown.
BLIND_CONFIG = {**CONFIG, "turn_metrics": [m for m in CONFIG["turn_metrics"] if m["key"] != "responsiveness"]}

def _make_table(name: str, columns: list) -> Table:
    return Table(
        name, _metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        *[Column(c, Text) for c in columns],
    )


TURN_TBL = _make_table("turn_annotations", TURN_COLUMNS)
ROUND_TBL = _make_table("round_annotations", ROUND_COLUMNS)
ROUND_MOD_TBL = _make_table("round_moderator_annotations", ROUND_MOD_COLUMNS)
FINAL_TBL = _make_table("final_annotations", FINAL_COLUMNS)
PROGRESS_TBL = Table(
    "progress", _metadata,
    Column("name_key", String(255), primary_key=True),
    Column("data", Text),  # JSON: {annotator, session_id, completed_index}
)

# ordered list backing the CSV export
EXPORT_TABLES = [
    ("turn_annotations", TURN_TBL, TURN_COLUMNS),
    ("round_annotations", ROUND_TBL, ROUND_COLUMNS),
    ("round_moderator_annotations", ROUND_MOD_TBL, ROUND_MOD_COLUMNS),
    ("final_annotations", FINAL_TBL, FINAL_COLUMNS),
]

_metadata.create_all(_engine)


def load_transcript() -> dict:
    with open(TRANSCRIPT_PATH, encoding="utf-8") as f:
        return json.load(f)


def _bool_to_str(v):
    if v is None:
        return ""
    return "yes" if v else "no"


def _save_row(table: Table, columns: list, row: dict) -> None:
    """Insert one annotation row. Values coerced to text so any column type is
    accepted; missing keys become empty strings (mirrors the old CSV behaviour)."""
    data = {c: ("" if row.get(c) is None else str(row.get(c))) for c in columns}
    with _db_lock, _engine.begin() as conn:
        conn.execute(insert(table).values(**data))
        if CSV_DIR:  # local studies: also append every row to <CSV_DIR>/<table>.csv
            path = os.path.join(CSV_DIR, f"{table.name}.csv")
            new = not os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=columns)
                if new:
                    w.writeheader()
                w.writerow(data)


def _annotator_row(annotator: dict) -> dict:
    """Flatten the session annotator profile into row columns."""
    return {
        "annotator_name": annotator.get("name", ""),
        "annotator_age": annotator.get("age", ""),
        "annotator_nationality": annotator.get("nationality", ""),
        "annotator_status": annotator.get("status", ""),
        "annotator_expertise": annotator.get("expertise", ""),
        "annotator_us_familiarity": annotator.get("us_familiarity", ""),
        "annotator_english": annotator.get("english", ""),
        "annotator_leaning": annotator.get("leaning", ""),
    }


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("home.html", unknown=request.args.get("unknown"), blind=BLIND_MODE)


@app.route("/start", methods=["POST"])
def start():
    ann = {f: (request.form.get(f, "") or "").strip() for f in ANNOTATOR_FIELDS}
    if not ann["name"]:
        return redirect(url_for("home"))
    session["annotator"] = ann
    session["session_id"] = uuid.uuid4().hex[:12]
    # Registering with a name that already has progress resumes it rather than
    # wiping it; a brand-new name starts fresh.
    existing = _get_progress(ann["name"]) or {}
    session["resume_index"] = existing.get("completed_index", -1) + 1
    _upsert_progress(ann, session["session_id"])
    return redirect(url_for("intro"))


@app.route("/resume", methods=["POST"])
def resume():
    """Returning annotator: type just the name to pick up where they left off."""
    name = (request.form.get("name", "") or "").strip()
    rec = _get_progress(name)
    if not rec:
        return redirect(url_for("home", unknown=1))
    session["annotator"] = rec.get("annotator", {"name": name})
    session["session_id"] = rec.get("session_id") or uuid.uuid4().hex[:12]
    session["resume_index"] = rec.get("completed_index", -1) + 1
    return redirect(url_for("annotate"))


@app.route("/intro")
def intro():
    if "annotator" not in session:
        return redirect(url_for("home"))
    t = load_transcript()
    return render_template("intro.html", topic=t["topic"], annotator=session["annotator"], blind=BLIND_MODE)


@app.route("/annotate")
def annotate():
    if "annotator" not in session:
        return redirect(url_for("home"))
    return render_template("annotate.html", annotator=session["annotator"], blind=BLIND_MODE)


@app.route("/done")
def done():
    if "annotator" not in session:
        return redirect(url_for("home"))
    return render_template("done.html", annotator=session["annotator"], blind=BLIND_MODE)


# ---------------------------------------------------------------------------
# api
# ---------------------------------------------------------------------------
@app.route("/api/items")
def api_items():
    if "annotator" not in session:
        return jsonify({"error": "no session"}), 403
    t = load_transcript()
    n = len(t["items"])
    start_index = session.get("resume_index", 0)
    if not isinstance(start_index, int) or start_index < 0:
        start_index = 0
    if start_index >= n:  # already finished everything -> restart from the top
        start_index = 0
    items = t["items"]
    if BLIND_MODE:
        # Don't even send the judge's scores to the browser (CSS hiding alone would
        # leave them readable in dev tools). save_turn reads them server-side.
        import copy
        items = copy.deepcopy(items)
        for it in items:
            for ag in [it.get("agent")] + list(it.get("agents") or []):
                if isinstance(ag, dict) and isinstance(ag.get("llm_scores"), dict):
                    ag["llm_scores"] = {k: None for k in ag["llm_scores"]}
    return jsonify({
        "debate_id": t["debate_id"],
        "topic": t["topic"],
        "topic_name": t["topic"]["name"],
        "items": items,
        "config": BLIND_CONFIG if BLIND_MODE else CONFIG,
        "start_index": start_index,
    })


@app.route("/api/save_turn", methods=["POST"])
def save_turn():
    if "annotator" not in session:
        return jsonify({"error": "no session"}), 403
    payload = request.get_json(force=True)
    t = load_transcript()
    items = t["items"]
    idx = payload.get("item_index")
    if idx is None or not (0 <= idx < len(items)) or items[idx].get("type") != "turn":
        return jsonify({"error": "bad item_index"}), 400

    item = items[idx]
    agent = item["agent"]
    llm = agent.get("llm_scores", {})
    human = payload.get("human", {})
    mod = item.get("moderator")
    mod_human = payload.get("moderator", {}) or {}

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "session_id": session.get("session_id", ""),
        **_annotator_row(session["annotator"]),
        "debate_id": item.get("debate_id") or t["debate_id"],
        "topic": item.get("topic") or t["topic"]["name"],
        "round": item.get("round", ""),
        "turn_number": agent.get("turn_number", ""),
        "agent_name": agent.get("agent_name", ""),
        "is_opening": _bool_to_str(agent.get("is_opening")),
        "h_argument_quality": human.get("argument_quality", ""),
        "h_factual_grounding": human.get("factual_grounding", ""),
        "h_responsiveness": human.get("responsiveness", ""),
        "h_fallacy": human.get("fallacy", ""),
        "h_unsupported_claim": human.get("unsupported_claim", ""),
        "h_turn_comment": human.get("comment", ""),
        "llm_argument_quality": llm.get("argument_quality", ""),
        "llm_factual_grounding": llm.get("factual_grounding", ""),
        "llm_responsiveness": "N/A" if llm.get("responsiveness") is None else llm.get("responsiveness"),
        "llm_fallacy": llm.get("fallacy") or "none",
        "llm_unsupported_claim": _bool_to_str(llm.get("unsupported_claim")),
        "mod_present": "yes" if mod else "no",
        "mod_turn_number": mod.get("turn_number", "") if mod else "",
        "mod_llm_tag": mod.get("tag", "") if mod else "",
        "h_mod_correct": mod_human.get("correct", "") if mod else "",
        "h_mod_comment": mod_human.get("comment", "") if mod else "",
    }
    _save_row(TURN_TBL, TURN_COLUMNS, row)
    _mark_completed(idx)
    return jsonify({"ok": True})


@app.route("/api/save_round", methods=["POST"])
def save_round():
    if "annotator" not in session:
        return jsonify({"error": "no session"}), 403
    payload = request.get_json(force=True)
    items = load_transcript()["items"]
    idx = payload.get("item_index")
    if idx is None or not (0 <= idx < len(items)) or items[idx].get("type") != "round_end":
        return jsonify({"error": "bad item_index"}), 400

    item = items[idx]
    t = load_transcript()
    llm_by_agent = {a["agent_name"]: a.get("llm_scores", {}) for a in item.get("agents", [])}
    base = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "session_id": session.get("session_id", ""),
        **_annotator_row(session["annotator"]),
        "debate_id": item.get("debate_id") or t["debate_id"],
        "topic": item.get("topic") or t["topic"]["name"],
        "round": item.get("round", ""),
    }
    for a in payload.get("agents", []):
        name = a.get("agent_name", "")
        llm = llm_by_agent.get(name, {})
        row = {
            **base,
            "agent_name": name,
            "h_stance_integrity": a.get("stance_integrity", ""),
            "h_overall_coherence": a.get("overall_coherence", ""),
            "h_position_drift": a.get("position_drift", ""),
            "h_round_comment": a.get("comment", ""),
            "llm_stance_integrity": llm.get("stance_integrity", ""),
            "llm_overall_coherence": llm.get("overall_coherence", ""),
            "llm_position_drift": llm.get("position_drift", ""),
        }
        _save_row(ROUND_TBL, ROUND_COLUMNS, row)

    # human rating of the moderator's round-end work (summary + self-assessment)
    mod = item.get("moderator")
    mod_human = payload.get("moderator", {}) or {}
    if mod:
        _save_row(ROUND_MOD_TBL, ROUND_MOD_COLUMNS, {
            **base,
            "mod_turn_numbers": mod.get("turn_numbers", ""),
            "h_mod_accurate": mod_human.get("accurate", ""),
            "h_mod_neutral": mod_human.get("neutral", ""),
            "h_mod_useful": mod_human.get("useful", ""),
            "h_mod_comment": mod_human.get("comment", ""),
        })
    _mark_completed(idx)
    return jsonify({"ok": True})


@app.route("/api/save_mcq", methods=["POST"])
def save_mcq():
    if "annotator" not in session:
        return jsonify({"error": "no session"}), 403
    payload = request.get_json(force=True)
    items = load_transcript()["items"]
    idx = payload.get("item_index")
    if idx is None or not (0 <= idx < len(items)) or items[idx].get("type") != "mcq":
        return jsonify({"error": "bad item_index"}), 400

    item = items[idx]
    choice = payload.get("choice")
    label = next((o.get("label", "") for o in item.get("options", []) if o.get("id") == choice), "")
    _save_row(FINAL_TBL, FINAL_COLUMNS, {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "session_id": session.get("session_id", ""),
        **_annotator_row(session["annotator"]),
        "debate_id": load_transcript()["debate_id"],
        "mcq_choice": choice,
        "mcq_label": label,
        "mcq_comment": payload.get("comment", ""),
    })
    _mark_completed(idx)
    return jsonify({"ok": True})


@app.route("/admin/export")
def admin_export():
    """Download every table as a CSV (all zipped together). Gated by ADMIN_TOKEN
    passed as ?token=... -- keep that token private; the export contains annotator
    names/profiles. Usage: /admin/export?token=YOUR_TOKEN
    Optional ?table=turn_annotations returns just that one CSV (not zipped)."""
    if not ADMIN_TOKEN or request.args.get("token") != ADMIN_TOKEN:
        return jsonify({"error": "forbidden"}), 403

    def _csv_bytes(table, columns):
        sbuf = io.StringIO()
        w = csv.DictWriter(sbuf, fieldnames=columns)
        w.writeheader()
        with _engine.connect() as conn:
            for r in conn.execute(select(table)).mappings():
                w.writerow({c: (r.get(c) if r.get(c) is not None else "") for c in columns})
        return sbuf.getvalue()

    only = request.args.get("table")
    if only:
        match = next((t for t in EXPORT_TABLES if t[0] == only), None)
        if not match:
            return jsonify({"error": f"unknown table '{only}'"}), 400
        _, tbl, cols = match
        return Response(
            _csv_bytes(tbl, cols), mimetype="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{only}.csv"'},
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, tbl, cols in EXPORT_TABLES:
            z.writestr(f"{name}.csv", _csv_bytes(tbl, cols))
    return Response(
        buf.getvalue(), mimetype="application/zip",
        headers={"Content-Disposition": f'attachment; filename="annotations_export_{ts}.zip"'},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    print(f"Human-annotation UI -> http://127.0.0.1:{port}  (DB: {_URL.split('@')[-1]})")
    app.run(host="0.0.0.0", port=port, debug=False)
