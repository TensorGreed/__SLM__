---
sidebar_position: 2
title: Quickstart
---

# Quickstart

From `git clone` to a real fine-tune and its before/after verdict, with no GPU and no Redis: most of the time is installs. This path uses the **local runtime** and the **Quick real run (CPU)** on the bundled **Demo · Support FAQ** starter; the quick run itself took 3.1 minutes from a fresh project to the verdict on our test machine (expect a few more on a laptop). For full-size training on a GPU, see [Real training](#real-training) at the end.

## Prerequisites

- Python 3.11+ (on Ubuntu the binary is `python3`) · Node 20.19+ or 22.12+ (Vite 7 requires one of these) · `pip`, `npm`.
- Two terminals (backend, frontend); a third for these docs is optional.

## 1. Clone + install

```sh
git clone https://github.com/TensorGreed/__SLM__.git brewslm
cd brewslm/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

On Linux, `pip install torch` from PyPI pulls the CUDA build (several GB of NVIDIA wheels), even on a machine with no GPU. For a CPU-only machine, install the CPU wheel first, then the rest:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt     # torch is already installed, so pip keeps the CPU build
```

The backend reads `backend/.env` (start it from `backend/`). `.env.example` sets `AUTH_BOOTSTRAP_API_KEY`, which gives the `admin` login admin rights; without a `.env`, `admin` is created as an engineer with **no project access** and you are stuck after login.

### No GPU, no Redis: turn on the local runtime

The default `TRAINING_BACKEND="external"` trains through a Celery worker, so without one a run stays queued. For this quickstart set one line in `backend/.env`:

```sh
sed -i.bak 's/^TRAINING_BACKEND=.*/TRAINING_BACKEND="local"/' .env && rm .env.bak
```

(`-i.bak` works with both GNU and macOS sed. Or edit the line by hand: `TRAINING_BACKEND="local"`.)

The backend then runs training itself (runtime `builtin.local_process`), one run at a time. It trains real weights, so the run gets the automatic before/after check. A backend restart stops a local run, and so does `uvicorn --reload` when it picks up a file change.

Only want to look around? `TRAINING_BACKEND="simulate"` plus `ALLOW_SIMULATED_TRAINING=true` walks the pipeline and draws a loss curve, but trains **no weights** and gets no verdict on **Results**.

## 2. Create the database and boot the backend

```sh
# still in backend/, venv active
uvicorn app.main:app --port 8000
# wait for "Application startup complete", then Ctrl-C
alembic stamp head
uvicorn app.main:app --reload --port 8000
```

The first boot creates `data/slm_platform.db` at the repo root and all its tables (`ALLOW_SQLITE_AUTOCREATE=true`). `alembic stamp head` marks that fresh DB as current, so later `alembic upgrade head` runs only apply new migrations. Do not run `alembic upgrade head` on a never-stamped DB: some early migrations use `ALTER COLUMN`, which SQLite refuses.

Check: `curl http://localhost:8000/api/health`. The Swagger UI is at `http://localhost:8000/docs`.

## 3. Boot the frontend

In a second terminal, from the repo root:

```sh
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`.

### Other ports

The UI calls `/api` on its own origin and Vite proxies it to `VITE_API_PROXY_TARGET` (default `http://localhost:8000`). To use other ports, for example backend 8100 and UI 5180:

```sh
# backend/
uvicorn app.main:app --reload --port 8100
# frontend/
VITE_API_PROXY_TARGET=http://localhost:8100 npm run dev -- --port 5180 --strictPort
```

Pass `--strictPort`: otherwise, when the port is taken, Vite silently starts on the next one. The browser only ever talks to the Vite origin, so no CORS change is needed; `CORS_ORIGINS` matters only for a page on another origin calling the API directly.

## 4. Log in

Auth is on by default (`AUTH_ENABLED=true`). Sign in as `admin` with the `API_KEY` from `backend/.env` (default `sk-mock-admin-key`).

## 5. Open the demo and train

1. On the project list, find **Demo · Support FAQ** and click **Open demo**. It creates a project with a CSV of support Q&A rows, a hand-labelled answer key and prepared train / validation / test splits.
2. On the project's **Overview**, follow the next step, **Run and monitor training**.
3. On **Train**, a machine without CUDA shows the **Quick real run (CPU)** card above the form (the Overview's next step links it too). It says what it will do (60 LoRA steps on the base model, SmolLM2-135M-Instruct here, then base vs fine-tuned on the test rows) and an estimated time. Click **Start quick run**, then **Launch** in the confirmation dialog. The form's own **Train** button is unchanged: it starts a full run with the form's settings.
4. The run trains for about a minute and a half, then the automatic lift check scores the base model and the fine-tune on the 21 test rows (the bell reads "Quick run (60 steps on CPU)"). Measured on a fresh install: 3.1 minutes from creating the project to the verdict.
5. **Results** → **Verdict** shows base vs fine-tuned with a "Quick run" note and the line that says what 21 rows can detect. On so few rows the change usually reads "within noise": a quick run shows the direction, not proof.

In simulate mode, **Train** → **Launch** completes in under a minute with a loss curve and no verdict.

A blank project (**+ New Project**) has no data yet: add some on **Data** (upload a file, import a dataset or generate examples) before Train or the Autopilot planner can run. The planner says so ("No training data yet … Add data first") with a link to **Data**.

## 6. API and CLI

With auth on, API calls need a Bearer token. Log in once:

```sh
TOKEN=$(curl -s -X POST http://localhost:8000/api/auth/local/login \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "sk-mock-admin-key"}' \
  | python3 -c 'import sys, json; print(json.load(sys.stdin)["token"])')

curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/api/projects
```

The CLI is `./brewslm` at the repo root (it is not on your `PATH`). `auth login --save` stores the token in `~/.brewslm/token`, and later commands use it:

```sh
./brewslm auth login --username admin --password sk-mock-admin-key --save
./brewslm doctor --project 1
```

The CLI talks to `http://127.0.0.1:8000/api` by default. For a backend elsewhere, set `BREWSLM_API_BASE` or pass `--api-base` (a bare `http://host:port` gets `/api` added):

```sh
BREWSLM_API_BASE=http://127.0.0.1:8100 ./brewslm doctor --project 1
```

## 7. (Optional) Boot the docs

```sh
cd slm-docs
npm install
npm run start
```

This site is then at `http://localhost:3001`. The `?` icon in the app's TopBar links here.

## Real training

To train real weights and get a verdict:

1. Set `TRAINING_BACKEND="external"` and `ALLOW_SIMULATED_TRAINING=false` in `backend/.env` (the `.env.example` values), and restart the backend. (The local runtime trains for real too, but in the backend process and one run at a time: fine for small models on CPU, not for long GPU runs.)
2. Start Redis and a Celery worker in another terminal: `cd backend && source .venv/bin/activate && celery -A app.worker.celery_app worker --loglevel=INFO --pool=threads --concurrency=2`. `.env.example` uses Redis DB 0 (broker) and 1 (results); change the index in `REDIS_URL`, `CELERY_BROKER_URL` and `CELERY_RESULT_BACKEND` if another local app uses them.
3. A GPU is strongly recommended; a tiny base model (the demo's SmolLM2-135M) also trains on CPU, slowly.

When a real run finishes, the automatic lift check evaluates the base model and the fine-tuned run on the same test examples (the bell shows it). **Results** → **Verdict** then says whether the run beat its base model and whether the change is more than noise.

## What you just did

- Cloned the repo, installed dependencies and created the database.
- Brought up the backend and the frontend.
- Opened a demo project with data, an answer key and prepared splits.
- Ran a real (quick) fine-tune on CPU and got its before/after verdict.
- Called the API and the CLI with a token.

The next page narrates a real project in more detail — see **[Build your first project](first-project.md)**.

## Common first-run hiccups

| Symptom | Fix |
|---|---|
| `python: command not found` | Use `python3 -m venv .venv`; inside the venv, `python` works. |
| After login you see no projects and can't create one | No `backend/.env`, so `admin` is an engineer with no project access. `cp .env.example .env` in `backend/`, restart the backend, log in again. |
| A training run stays **queued** | The default backend is `external`, which needs Redis + a Celery worker. Start one, or switch to the local runtime (step 1). |
| The Quick real run card is missing | It shows only when the backend finds no CUDA (on a GPU machine, use **Train**). With a GPU hidden on purpose, check that PyTorch is installed in the backend's venv. |
| "Run #N is already running on this machine" | The local runtime trains one run at a time; wait for it or cancel it on **Train**. |
| `Alembic head mismatch` on backend startup | Never-stamped DB (made by auto-create): `cd backend && alembic stamp head`. Otherwise `cd backend && alembic upgrade head`. Or move `data/slm_platform.db` aside to rebuild it (loses its data). |
| `401 Authentication required` from curl / the CLI | Log in first (step 6) and send `Authorization: Bearer $TOKEN`; for the CLI, `./brewslm auth login --username admin --save`. |
| The UI loads but every request fails | The Vite proxy points at the wrong backend: set `VITE_API_PROXY_TARGET` to the backend's URL and restart `npm run dev`. |
| `ModuleNotFoundError: app` from the CLI | Use `./brewslm` from the repo root (it uses `backend/.venv`), or activate the backend venv. |
| Geist font flickers on first paint | Loaded fresh from Google Fonts. Self-host via `@fontsource/geist` if it bothers you. |
| The terminal scrolls SQL non-stop | `DEBUG=true` in `.env` (or no `.env` at all: the code default is on) echoes every query; set `DEBUG=false`. The example `.env` ships with it off. |

## Next

- [Build your first project](first-project.md) — narrated end-to-end walkthrough.
- [Pipeline overview](../workflows/pipeline-overview.md) — the 11-stage pipeline.
- [Concepts → Architecture](../concepts/architecture.md) — the mental model.
