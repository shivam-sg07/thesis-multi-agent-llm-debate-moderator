# Round & Topic annotation app — database setup

**Recommendation: use a SEPARATE database from the turn-level app.** The old
round/topic human scores were collected without full transcripts, so they are not
valid and should not be mixed with these new, valid scores. Keeping this app in its
own database means there is zero chance of the two getting confused. (The app works
with any `DATABASE_URL`, so this is just a config choice — no code change.)

Your **turn-level** human scores remain valid and stay where they are. Only the old
**round/topic** scores are being replaced by this app.

## 1. Point this app at a NEW/clean database
- Easiest: create a **new Supabase project** (or a new database) and use its
  connection string as `DATABASE_URL` for this app only.
- The app auto-creates its tables on first connect (if the DB role has `CREATE`),
  or run this once in that project's **SQL Editor**:

```sql
create table if not exists round_quality_annotations (
  id serial primary key,
  timestamp text, session_id text,
  annotator_name text, annotator_age text, annotator_nationality text, annotator_status text,
  annotator_expertise text, annotator_us_familiarity text, annotator_english text, annotator_leaning text,
  debate_id text, topic text, round text,
  h_factual_consistency text, h_stance_integrity text, h_engagement_depth text, h_round_comment text,
  llm_factual_consistency text, llm_stance_integrity text, llm_engagement_depth text
);

create table if not exists topic_quality_annotations (
  id serial primary key,
  timestamp text, session_id text,
  annotator_name text, annotator_age text, annotator_nationality text, annotator_status text,
  annotator_expertise text, annotator_us_familiarity text, annotator_english text, annotator_leaning text,
  debate_id text, topic text, agent_name text,
  h_overall_coherence text, h_position_drift text, h_topic_comment text,
  llm_overall_coherence text, llm_position_drift text
);

create table if not exists progress_rt (
  name_key varchar(255) primary key,
  data text
);
```

The **same annotators** just re-enter their **same name** here — their round/topic
scores are stamped with `annotator_name`, so you can still match a person across the
two studies by name if you want, even though the databases are separate.

## 2. Remove the OLD (false) round/topic scores
These were collected in the turn-level app's database without full transcripts. To
delete them there (your TURN-level scores in `turn_annotations` are kept):

```sql
-- run in the OLD (turn-level app) database, NOT the new one
drop table if exists round_annotations;
drop table if exists round_moderator_annotations;
-- turn_annotations and final_annotations stay — they are valid.
```
(If you'd rather keep them for the record, just don't use them in analysis — but the
thesis should state these were invalid and were superseded by this study.)

## 3. Deploy (separate service, separate DB)
Create a **second Render Web Service** from this repo:
```
DATABASE_URL      = <the NEW/clean database connection string>   # NOT the turn-level DB
ADMIN_TOKEN       = <a private token for /admin/export>
ANNOTATION_SECRET = <any long random string>
```
Start command: `gunicorn annotation_rt.app:app`.
Use Supabase's **pooler** URI (port 6543) for Render, as the turn-level app does.

## 4. Run locally (no Supabase needed)
```
python -m annotation_rt.app      # http://127.0.0.1:5003  -> local SQLite file
```

## 5. Export
`GET /admin/export?token=YOUR_ADMIN_TOKEN` → zip of
`round_quality_annotations.csv` + `topic_quality_annotations.csv`.

## Which scores feed the thesis
- **Turn-level** validation → old `turn_annotations` (valid, unchanged).
- **Round-level + topic-level** validation → the NEW tables from this app.
- Old round/topic human scores → **dropped / not used.**
