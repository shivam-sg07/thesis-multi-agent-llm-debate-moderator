# Deploying the annotation app (Render + Supabase)

The app is standalone (no LLM/Qdrant). Data lives in **Postgres** so it survives
redeploys/restarts. Locally it uses a SQLite file automatically — you only need
Postgres for the shared, deployed version.

---

## 1. Create the database (Supabase — free)

1. Go to **supabase.com** → sign in → **New project**. Pick a name + a strong DB
   password (save it), choose the nearest region. Wait ~2 min for it to spin up.
2. **Project Settings → Database → Connection string → URI**, and copy the
   **"Connection pooling" / Session** URI (host contains `pooler.supabase.com`,
   port `6543`). It looks like:
   ```
   postgresql://postgres.abcxyz:[YOUR-PASSWORD]@aws-0-...pooler.supabase.com:6543/postgres
   ```
   Replace `[YOUR-PASSWORD]` with the DB password from step 1. This is your
   `DATABASE_URL`. (The app creates its tables automatically on first boot.)

> Tip: append `?sslmode=require` to the URL if Supabase asks for SSL.

## 2. Deploy the app (Render — free)

1. Push this repo to **GitHub** (it already contains `render.yaml`).
2. On **render.com** → **New → Blueprint** → connect the repo. Render reads
   `render.yaml` and creates a free web service.
3. In the service's **Environment**, set:
   - `DATABASE_URL` = the Supabase URI from step 1  *(set manually — not auto)*
   - `ADMIN_TOKEN` = auto-generated (copy it somewhere private; you need it to
     download data) — or set your own long random string.
   - `ANNOTATION_SECRET` = auto-generated (leave it).
4. Deploy. Your app is at `https://debate-annotation.onrender.com` (or similar).

> Render's free tier sleeps after ~15 min idle; the first visitor then waits
> ~30 s while it wakes. Harmless for a survey.

## 3. Send it to annotators

Just share the base URL, e.g. `https://debate-annotation.onrender.com/`.
Each person enters their name, does the study, and can **pause and resume** by
re-entering the same name (progress is stored server-side).

## 4. Get the data out (for analysis)

Download everything as CSVs (zipped), any time:
```
https://<your-app>.onrender.com/admin/export?token=YOUR_ADMIN_TOKEN
```
Gives a zip of `turn_annotations.csv`, `round_annotations.csv`,
`round_moderator_annotations.csv`, `final_annotations.csv` — same columns as
before, ready for pandas. One table only:
```
/admin/export?token=YOUR_ADMIN_TOKEN&table=turn_annotations
```
**Keep the token private** — the export contains annotator names/profiles.

You can also browse/filter/export rows directly in the **Supabase → Table
Editor**.

---

## Running locally (unchanged)
```
python -m annotation.app          # http://127.0.0.1:5002, uses SQLite
```
To test the export locally, set a token first:
```
ADMIN_TOKEN=dev python -m annotation.app
# then: http://127.0.0.1:5002/admin/export?token=dev
```
