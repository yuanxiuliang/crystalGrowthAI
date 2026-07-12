# Crystal AI Web Sub-Project

This folder contains a self-contained web demo for crystal-growth prediction:

- `web/backend`: FastAPI inference service (PyTorch model + featurization)
- `web/frontend`: Static pages (Home / Model / Database / Blog / Contact)
- `web/pack_runtime.sh`: Utility script to package runtime model/data artifacts

The backend serves both API and frontend pages.

## What It Does

- Accepts a target chemical formula (for example, `Bi2Se3`)
- Computes Magpie composition features
- Runs a route-generation Transformer to predict candidate growth routes (`Flux` / `CVT`) with raw reactants, additives/transport agents, and thermal profiles
- Renders the result on `/predictor`
- Supports EN/ZH UI toggle in the navigation bar

## Directory Layout

```text
web/
  backend/
    app.py
    requirements.txt
    runtime/
      v2/
        models/
        features/
        lib/
        data/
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
  "formula_std": "Bi2Se3",
  "target_elements": ["Bi", "Se"],
  "unknown_formula_tokens": [],
  "beam_size": 20,
  "raw_candidate_count": 20,
  "checkpoint_path": ".../v2.0.0_run1.best.pth",
  "routes": [
    {
      "rank": 1,
      "display_probability": 0.51,
      "logprob": -12.3,
      "method": "Flux",
      "raw_reactants": [],
      "adtv_reactants": [],
      "element_coverage_ok": true,
      "growth": {
        "T_s": 755.0,
        "T_e": 505.0,
        "dur": 87.5
      }
    }
  }
}
```

## Runtime Assets

`app.py` loads artifacts from:

- `web/backend/runtime/v2/models/v2.0.0_run1.best.pth`
- `web/backend/runtime/v2/features/input_vocab.json`
- `web/backend/runtime/v2/features/output_vocab.json`
- `web/backend/runtime/v2/lib/config/token_meta.json`
- `web/backend/runtime/v2/lib/config/bucket_config.json`
- `web/backend/runtime/v2/lib/rawLib/reactant_element_map.json`
- `web/backend/runtime/v2/data/mappings/*.json`

If these files are missing/outdated, refresh the `web/backend/runtime/v2/` bundle.

## Package Runtime Assets

From repository root:

```bash
bash web/pack_runtime.sh
```

The script validates the self-contained `web/backend/runtime/v2/` bundle.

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

