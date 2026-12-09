# DDoS Attack Prediction

An end-to-end DDoS detection service built from a CICIDS2017 notebook, reshaped
into a FastAPI backend and a Streamlit dashboard.

- **Clean** flow data: strip headers, coerce numerics, drop constants,
  infinities, missing rows and duplicates, then stratified-sample.
- **Train** a `StandardScaler` + `RandomForestClassifier` pipeline with a
  held-out split.
- **Evaluate** with accuracy, precision, recall, F1, balanced accuracy, MCC,
  ROC-AUC, per-class metrics and a confusion matrix.
- **Detect** DDoS traffic in a batch, on a whole dataset, or on a manual flow,
  with per-prediction feature contributions.
- **Explain** every decision and keep a rolling detection history.

## Architecture

```text
browser  ->  Streamlit frontend (:$PORT)
                    |  HTTP 127.0.0.1:8000/api
             FastAPI backend
                    |
      +-------------+-------------+
      |             |             |
  data.py       modeling.py    store.py
  cleaning      RF pipeline    JSONL history
```

Both processes are started by `start.sh`, which is what Render runs.

## Held-out performance

The dashboard reports metrics after every training run. A 100-tree model on the
bundled CICIDS slice reaches about:

| Accuracy | Precision | Recall | F1 | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: |
| 98.7% | 100% | 94.7% | 97.3% | 0.99 |

Metrics depend on the dataset, the train/test split and the hyperparameters you
choose. Treat them as demo numbers, not production guarantees.

## Quick start (local)

Requires Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Terminal 1 - API
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 - dashboard
streamlit run frontend/streamlit_app.py
```

Open <http://localhost:8501>. The dashboard expects the API at
`http://127.0.0.1:8000/api`; override it with `DDOS_API_URL`.

On Linux/macOS `bash start.sh` starts both processes on `$PORT`.

## Using the dashboard

| Page | What it does |
| --- | --- |
| **Dashboard** | Overview, bundled-sample shortcut, one-click demo training |
| **Data** | Create from the bundled sample, generate synthetic DDoS flows, upload CSV/TSV/Excel/JSON/Parquet, inspect and delete |
| **Train** | Configure and train a Random Forest, view metrics, feature importance, ROC curve and per-class report |
| **Detect** | Score held-out rows, a dataset, or a manual flow; inspect feature contributions |
| **History** | Attack timeline, risk distribution and the latest predictions |

The **Train a demo model** button generates a balanced synthetic DDoS dataset
and fits a model, so the deployed app is usable immediately.

## Data

The full CICIDS2017 capture is **not** committed. Only a compact slice lives in
[`data/samples/cicids_morning_sample.csv`](data/samples/cicids_morning_sample.csv)
(4,000 rows, ~1.3 MB, BENIGN + Bot) so the repository stays small.

Upload a larger CSV from the **Data** page (up to `DDOS_MAX_UPLOAD_MB`), or set
`DDOS_DATA_DIR` to a persistent directory outside the repository.

Runtime artefacts (`data/datasets/`, `data/models/`, `data/detections.jsonl`)
are ignored by git.

## API

Interactive docs are served at `/docs`. Main endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Liveness and sample availability |
| GET | `/api/overview` | Counters and recent activity |
| POST | `/api/datasets/upload` | Upload a table |
| POST | `/api/datasets/sample` | Create from the bundled slice |
| POST | `/api/datasets/synthetic` | Generate synthetic flows |
| POST | `/api/models/train` | Train on a dataset |
| POST | `/api/models/demo` | Generate data and train in one step |
| GET | `/api/models/{id}/features` | Feature names, medians and importance |
| GET | `/api/models/{id}/report` | Markdown report |
| POST | `/api/detect` | Score flows and explain predictions |
| GET | `/api/detections/summary` | Detection history summary |
| POST | `/api/quickstart` | Stateless: generate flows, train and score in one call |
| POST | `/api/analyze` | Stateless: clean an upload, train and score in one call |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/models/demo \
  -H "Content-Type: application/json" \
  -d '{"rows": 8000, "attack_fraction": 0.2, "n_estimators": 100}'
```

## Deploy on Render

1. Push this repository to GitHub.
2. Render: **New → Blueprint**, pick the repository, apply
   [`render.yaml`](render.yaml).
3. Wait for the build. Streamlit is served on the Render URL; FastAPI stays
   private on `127.0.0.1:8000`.

Free instances have 512 MB RAM and sleep after inactivity, so the first request
after a cold start takes a few seconds. Use the **Train a demo model** button to
warm the service.

## Deploy on Vercel

Streamlit cannot run on Vercel's serverless runtime, so this repository ships a
static dashboard in `public/` plus two stateless endpoints. Vercel serves the
dashboard from its CDN and runs the FastAPI app as a Python function.

1. Push this repository to GitHub.
2. In Vercel: **Add New → Project → Import Git Repository**, select the
   repository and press **Deploy**. No build settings are required.
3. Open the generated `*.vercel.app` URL. The dashboard calls
   `POST /api/quickstart` for the synthetic demo and `POST /api/analyze` for
   uploads.
4. Optionally set any `DDOS_*` environment variables in
   **Settings → Environment Variables**.

Notes for the serverless deployment:

- `vercel.json` uses Vercel's `services` model. `ddos-sentinel` runs the FastAPI
  app (`entrypoint: app.main:app`) and `dashboard` serves the static `public/`
  folder. Rewrites send `/api/*`, `/docs`, `/redoc` and `/openapi.json` to the
  Python service and everything else to the dashboard.
- The service installs `requirements-vercel.txt`, a slim runtime set that omits
  Streamlit, Plotly and PyArrow to stay within function bundle limits.
- Add `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` in **Settings → Environment
  Variables** before deploying so the pandas/scikit-learn stack fits in one
  function bundle.
- Functions can only write to `/tmp`; the app switches its data directory there
  automatically when `VERCEL` is set. Nothing persists between invocations.
- `/api/quickstart` and `/api/analyze` return the trained model's metrics,
  confusion matrix, feature importances and highest-risk flows in a single
  response, so the dashboard never depends on saved state.
- Request bodies are capped at about 4.5 MB. Keep uploads small; the bundled
  sample is enough for a demo.

To preview the Vercel setup locally, run `npx vercel dev` and open the local
Vercel URL.

## Tests

```bash
python -m pytest -q
```

The suite covers cleaning, profiling, training, prediction, uploads and history
using a temporary data directory.

## Project layout

```text
DDoS-Attack-Prediction/
├── app/
│   ├── main.py          # FastAPI entry point
│   ├── config.py        # environment settings
│   ├── schemas.py       # request models
│   ├── api/routes.py    # REST endpoints
│   ├── api/quick.py     # stateless endpoints for Vercel
│   └── core/
│       ├── data.py      # cleaning + profiling
│       ├── features.py  # feature helpers
│       ├── modeling.py  # train / predict / evaluate
│       ├── reporting.py # markdown reports
│       ├── store.py     # dataset + model + history store
│       └── synthetic.py # synthetic DDoS generator
├── frontend/streamlit_app.py
├── public/              # static dashboard for Vercel
├── data/samples/        # compact CICIDS slice (committed)
├── tests/
├── start.sh             # FastAPI + Streamlit for Render
├── render.yaml          # Render blueprint
└── vercel.json          # Vercel function config
```

## Notes

- All state is file-based, so a free Render instance may lose trained models on
  redeploy. Retraining takes a few seconds with the demo button.
- Do not commit `.env`; use `.env.example` as a template.
