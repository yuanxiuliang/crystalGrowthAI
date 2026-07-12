# Crystal AI Web Sub-Project

This folder contains a self-contained web demo for crystal-growth prediction:

- `web/backend`: FastAPI inference service (PyTorch model + featurization)
- `web/frontend`: Static pages (Home / Model / Database / Blog / Contact)
- `web/pack_runtime.sh`: Utility script to package runtime model/data artifacts

The backend serves both API and frontend pages.

## What It Does

- Accepts a target chemical formula (for example, `Bi2Se3`)
- Computes Magpie composition features
- Runs a multi-head model to predict growth method (`flux` or `CVT`), feed strategy, additive type/ratio, thermal profile (`T_high`, `T_low`, `duration`), and suggested raw-material candidates with heuristic ratios
- Renders the result on `/predictor`
- Supports EN/ZH UI toggle in the navigation bar

## Directory Layout

```text
web/
  backend/
    app.py
    requirements.txt
    runtime/
      model/
      features/
      lib/
  frontend/
    index.html
    predictor.html
    search.html
    blog.html
    contact.html
    style.css
    main.js
    i18n.js
  pack_runtime.sh
```

## Prerequisites

- Python 3.10+ (3.12 recommended)
- `pip`
- OS: Windows / macOS / Linux

Note:
- `web/backend/requirements.txt` currently lists core dependencies.
- `app.py` also imports `pymatgen` and `joblib`, so install them as well.

## Run Locally

Run from the repository root (the parent folder of `web/`).

### Windows (PowerShell, no activation required)

```powershell
cd C:\path\to\repo

python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r web\backend\requirements.txt
.\.venv\Scripts\python -m pip install pymatgen joblib

.\.venv\Scripts\python -m uvicorn web.backend.app:app --reload --port 8000
```

### macOS / Linux

```bash
cd /path/to/repo

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r web/backend/requirements.txt
python -m pip install pymatgen joblib

python -m uvicorn web.backend.app:app --reload --port 8000
```

Open in browser:

- Home: `http://127.0.0.1:8000/`
- Model: `http://127.0.0.1:8000/predictor`
- Database: `http://127.0.0.1:8000/search`
- Blog: `http://127.0.0.1:8000/blog`
- Contact: `http://127.0.0.1:8000/contact`

## API

### `POST /predict`

Request body:

```json
{
  "formula": "Bi2Se3"
}
```

Response shape (example keys):

```json
{
  "formula": "Bi2Se3",
  "method": "flux",
  "method_display": "flux growth",
  "method_probs": {
    "flux": 0.73,
    "CVT": 0.27
  },
  "strategy_code": "S2",
  "strategy_text": "halide-rich feed",
  "additive_class_id": 18,
  "additive_role": "flux",
  "additive_formula": "I",
  "additive_ratio": 3.2,
  "thermal": {
    "T_high": 950.0,
    "T_low": 780.0,
    "duration_h": 72.0
  },
  "raw_selected": [
    {
      "formula": "Bi",
      "prob": 0.94
    }
  ],
  "raw_ratios": {
    "Bi": 2.0
  }
}
```

## Runtime Assets

`app.py` loads artifacts from:

- `web/backend/runtime/model/rawdata_v1.pth`
- `web/backend/runtime/features/raw_features.pkl`
- `web/backend/runtime/features/feature_cols.json`
- `web/backend/runtime/features/additive_vocab.json`
- `web/backend/runtime/lib/raw_table.json`

If these files are missing/outdated, regenerate runtime assets.

## Package Runtime Assets

From repository root:

```bash
bash web/pack_runtime.sh
```

The script copies model/features/raw table into `web/backend/runtime/` and derives:

- `feature_cols.json`
- `additive_vocab.json`

Expected source files used by the script:

- `models/rawdata_v1.pth`
- `features/raw_features.pkl`
- `lib/rawLib/raw_table.json`

## Development Notes

- Static frontend is mounted at `/static` by FastAPI.
- Page routes are served by backend (`/`, `/predictor`, `/search`, `/blog`, `/contact`).
- CORS is currently open (`allow_origins=["*"]`) for demo convenience.
- Predictor result text is rendered by `web/frontend/main.js`.
- Language toggle and dictionary logic live in `web/frontend/i18n.js`.

## Troubleshooting

- If `python` points to `WindowsApps\python.exe`, disable App Execution Alias for `python.exe` / `python3.exe`, or install proper Python and reopen terminal.
- If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process Bypass` or use the "no activation" commands above.
- If you see `ModuleNotFoundError` for `pymatgen` or `joblib`, install in the active environment with `python -m pip install pymatgen joblib`.
