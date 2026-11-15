"""
annotation_rt/app.py

A SECOND human-annotation app — a sibling of annotation/app.py — but built for the
ROUND-LEVEL and TOPIC-LEVEL metrics, which need the COMPLETE round / COMPLETE debate
in front of the annotator (the turn-by-turn app couldn't support them). It shows a full
5-round, 5-party debate; annotators rate each round, then each party across the whole
debate. Same annotator profile + same Supabase database as the turn-level app (new
tables), so the SAME people's scores join cleanly.

Run:  python -m annotation_rt.app     (or: python annotation_rt/app.py)
Port: 5003  (turn app = 5002, debate UI = 5001 — all three can run at once)
"""
import csv, io, json, os, threading, uuid, zipfile
from datetime import datetime
from statistics import mean

from flask import (Flask, Response, jsonify, redirect, render_template,
                   request, session, url_for)
from sqlalchemy import (Column, Integer, MetaData, String, Table, Text,
                        create_engine, insert, select, update)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRANSCRIPT_PATH = os.path.join(DATA_DIR, "transcript.json")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "").strip()

app = Flask(__name__)
app.secret_key = os.environ.get("ANNOTATION_SECRET", "dev-annotation-secret-change-me")
_db_lock = threading.Lock()


def _db_url() -> str:
    url = (os.environ.get("DATABASE_URL") or "").strip()
    if not url:
        os.makedirs(DATA_DIR, exist_ok=True)
        return "sqlite:///" + os.path.join(DATA_DIR, "annotations_rt.db")
    if url.startswith("postgres://"):
        url = "postgresql+psycopg2://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]
    return url


_URL = _db_url()
_engine = create_engine(_URL, pool_pre_ping=True, future=True,
                        connect_args={"check_same_thread": False} if _URL.startswith("sqlite") else {})

ANNOTATOR_FIELDS = ["name", "age", "nationality", "status", "expertise",
                    "us_familiarity", "english", "leaning"]

# ---- the metrics this app collects (round-level + topic-level only) ----
CONFIG = {
    "round_metrics": [
        {"key": "factual_consistency", "label": "Factual consistency",
         "help": "Across this round, did the parties avoid contradicting themselves, and did they address challenges to their claims (clarify / defend / narrow) rather than ignore them?"},
        {"key": "stance_integrity", "label": "Stance integrity",
         "help": "Did each party hold a traceable position through the round — any shift being a reasoned refinement, not a quiet flip or dropped claim?"},
        {"key": "engagement_depth", "label": "Engagement depth",
         "help": "Did the round keep advancing with new evidence/arguments and genuine back-and-forth, or did it stall and repeat the same points?"},
    ],
    "topic_metrics": [
        {"key": "overall_coherence", "label": "Overall coherence",
         "help": "Across all 5 rounds, did this party hold ONE consistent, non-contradictory position (reasoned refinement is fine), and address the challenges raised against it?"},
        {"key": "position_drift", "label": "Distinctiveness (vs. drift)",
         "help": "Did this party keep a DISTINCT position true to its values, or drift toward a bland, middle-of-the-road consensus shared with the others? (High = stayed distinct / low drift.)"},
    ],
    "scale": [1, 2, 3, 4, 5],
}

ROUND_Q_COLUMNS = [
    "timestamp", "session_id",
    "annotator_name", "annotator_age", "annotator_nationality", "annotator_status",
    "annotator_expertise", "annotator_us_familiarity", "annotator_english", "annotator_leaning",
    "debate_id", "topic", "round",
    "h_factual_consistency", "h_stance_integrity", "h_engagement_depth", "h_round_comment",
    "llm_factual_consistency", "llm_stance_integrity", "llm_engagement_depth",
]
TOPIC_Q_COLUMNS = [
    "timestamp", "session_id",
    "annotator_name", "annotator_age", "annotator_nationality", "annotator_status",
    "annotator_expertise", "annotator_us_familiarity", "annotator_english", "annotator_leaning",
    "debate_id", "topic", "agent_name",
    "h_overall_coherence", "h_position_drift", "h_topic_comment",
    "llm_overall_coherence", "llm_position_drift",
]

_metadata = MetaData()


def _make_table(name, columns):
    return Table(name, _metadata, Column("id", Integer, primary_key=True, autoincrement=True),
                 *[Column(c, Text) for c in columns])


ROUND_Q_TBL = _make_table("round_quality_annotations", ROUND_Q_COLUMNS)
TOPIC_Q_TBL = _make_table("topic_quality_annotations", TOPIC_Q_COLUMNS)
PROGRESS_TBL = Table("progress_rt", _metadata,
                     Column("name_key", String(255), primary_key=True), Column("data", Text))
EXPORT_TABLES = [("round_quality_annotations", ROUND_Q_TBL, ROUND_Q_COLUMNS),
                 ("topic_quality_annotations", TOPIC_Q_TBL, TOPIC_Q_COLUMNS)]
_metadata.create_all(_engine)


def load_transcript():
    with open(TRANSCRIPT_PATH, encoding="utf-8") as f:
        t = json.load(f)
    # Back-compat: a single-debate file {rounds:...} is wrapped as one debate.
    if "debates" not in t:
        t = {"debates": [t]}
    return t


def build_items(trans):
    """Flat wizard sequence across all debates:
    [debate0 round pages..., debate0 topic page, 'switch' to next topic,
     debate1 round pages..., debate1 topic page, ...]."""
    items = []
    for di, deb in enumerate(trans["debates"]):
        if di > 0:
            items.append({"kind": "switch", "d": di})
        for ri in range(len(deb["rounds"])):
            items.append({"kind": "round", "d": di, "r": ri})
        items.append({"kind": "topic", "d": di})
    return items


# ---------- resume-by-name (own progress table, keyed by name) ----------
def _progress_key(name):
    # Case- and whitespace-insensitive, so "Shivam Gupta", "shivam gupta",
    # "  Shivam   Gupta " all resolve to the same person.
    return " ".join((name or "").split()).lower()


def _get_progress(name):
    key = _progress_key(name)
    if not key:
        return None
    with _engine.connect() as conn:
        row = conn.execute(select(PROGRESS_TBL.c.data).where(PROGRESS_TBL.c.name_key == key)).fetchone()
    return json.loads(row[0]) if row else None


def _upsert_progress(annotator, session_id, completed_index=None):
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
        exists = conn.execute(select(PROGRESS_TBL.c.name_key).where(PROGRESS_TBL.c.name_key == key)).fetchone()
        if exists:
            conn.execute(update(PROGRESS_TBL).where(PROGRESS_TBL.c.name_key == key).values(data=payload))
        else:
            conn.execute(insert(PROGRESS_TBL).values(name_key=key, data=payload))


def _mark_completed(item_index):
    if item_index is None or "annotator" not in session:
        return
    _upsert_progress(session["annotator"], session.get("session_id", ""), item_index)


def _save_row(table, columns, row):
    data = {c: ("" if row.get(c) is None else str(row.get(c))) for c in columns}
    with _db_lock, _engine.begin() as conn:
        conn.execute(insert(table).values(**data))


def _annotator_row(a):
    return {f"annotator_{k}": a.get(k, "") for k in ANNOTATOR_FIELDS}


def _round_llm_mean(round_obj, metric):
    vals = []
    for ag, sc in (round_obj.get("llm_scores") or {}).items():
        v = sc.get(metric)
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            pass
    return round(mean(vals), 2) if vals else ""


# ------------------------------- pages -------------------------------
@app.route("/")
def home():
    return render_template("home.html", unknown=request.args.get("unknown"))


@app.route("/start", methods=["POST"])
def start():
    ann = {f: (request.form.get(f, "") or "").strip() for f in ANNOTATOR_FIELDS}
    if not ann["name"]:
        return redirect(url_for("home"))
    session["annotator"] = ann
    session["session_id"] = uuid.uuid4().hex[:12]
    existing = _get_progress(ann["name"]) or {}
    session["resume_index"] = existing.get("completed_index", -1) + 1
    _upsert_progress(ann, session["session_id"])
    return redirect(url_for("intro"))


@app.route("/resume", methods=["POST"])
def resume():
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
    debs = t["debates"]
    return render_template("intro.html", annotator=session["annotator"],
                           topics=[d["topic"]["name"] for d in debs],
                           n_rounds=len(debs[0]["rounds"]), n_debates=len(debs),
                           agents=debs[0]["agents"])


@app.route("/annotate")
def annotate():
    if "annotator" not in session:
        return redirect(url_for("home"))
    return render_template("annotate.html", annotator=session["annotator"])


@app.route("/done")
def done():
    if "annotator" not in session:
        return redirect(url_for("home"))
    return render_template("done.html", annotator=session["annotator"])


# -------------------------------- api --------------------------------
@app.route("/api/transcript")
def api_transcript():
    if "annotator" not in session:
        return jsonify({"error": "no session"}), 403
    t = load_transcript()
    items = build_items(t)
    n_items = len(items)
    start_index = session.get("resume_index", 0)
    if not isinstance(start_index, int) or start_index < 0 or start_index >= n_items:
        start_index = 0
    return jsonify({"debates": t["debates"], "items": items, "config": CONFIG,
                    "start_index": start_index, "n_items": n_items})


@app.route("/api/save_round", methods=["POST"])
def save_round():
    if "annotator" not in session:
        return jsonify({"error": "no session"}), 403
    p = request.get_json(force=True)
    t = load_transcript()
    items = build_items(t)
    idx = p.get("item_index")
    if idx is None or not (0 <= idx < len(items)) or items[idx]["kind"] != "round":
        return jsonify({"error": "bad item_index"}), 400
    it = items[idx]
    deb = t["debates"][it["d"]]
    ro = deb["rounds"][it["r"]]
    h = p.get("human", {})
    _save_row(ROUND_Q_TBL, ROUND_Q_COLUMNS, {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "session_id": session.get("session_id", ""), **_annotator_row(session["annotator"]),
        "debate_id": deb["debate_id"], "topic": deb["topic"]["name"], "round": ro["round"],
        "h_factual_consistency": h.get("factual_consistency", ""),
        "h_stance_integrity": h.get("stance_integrity", ""),
        "h_engagement_depth": h.get("engagement_depth", ""),
        "h_round_comment": h.get("comment", ""),
        "llm_factual_consistency": _round_llm_mean(ro, "factual_consistency"),
        "llm_stance_integrity": _round_llm_mean(ro, "stance_integrity"),
        "llm_engagement_depth": _round_llm_mean(ro, "engagement_depth"),
    })
    _mark_completed(idx)
    return jsonify({"ok": True})


@app.route("/api/save_topic", methods=["POST"])
def save_topic():
    if "annotator" not in session:
        return jsonify({"error": "no session"}), 403
    p = request.get_json(force=True)
    t = load_transcript()
    items = build_items(t)
    idx = p.get("item_index")
    if idx is None or not (0 <= idx < len(items)) or items[idx]["kind"] != "topic":
        return jsonify({"error": "bad item_index"}), 400
    deb = t["debates"][items[idx]["d"]]
    llm = deb.get("topic_llm_scores", {})
    base = {"timestamp": datetime.now().isoformat(timespec="seconds"),
            "session_id": session.get("session_id", ""), **_annotator_row(session["annotator"]),
            "debate_id": deb["debate_id"], "topic": deb["topic"]["name"]}
    for a in p.get("agents", []):
        name = a.get("agent_name", "")
        al = llm.get(name, {})
        _save_row(TOPIC_Q_TBL, TOPIC_Q_COLUMNS, {
            **base, "agent_name": name,
            "h_overall_coherence": a.get("overall_coherence", ""),
            "h_position_drift": a.get("position_drift", ""),
            "h_topic_comment": a.get("comment", ""),
            "llm_overall_coherence": al.get("overall_coherence", ""),
            "llm_position_drift": al.get("position_drift", ""),
        })
    _mark_completed(idx)
    return jsonify({"ok": True})


@app.route("/admin/export")
def admin_export():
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
        match = next((x for x in EXPORT_TABLES if x[0] == only), None)
        if not match:
            return jsonify({"error": f"unknown table '{only}'"}), 400
        _, tbl, cols = match
        return Response(_csv_bytes(tbl, cols), mimetype="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{only}.csv"'})
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, tbl, cols in EXPORT_TABLES:
            z.writestr(f"{name}.csv", _csv_bytes(tbl, cols))
    return Response(buf.getvalue(), mimetype="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="rt_annotations_{ts}.zip"'})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5003))
    print(f"Round/Topic annotation UI -> http://127.0.0.1:{port}  (DB: {_URL.split('@')[-1]})")
    app.run(host="0.0.0.0", port=port, debug=False)
