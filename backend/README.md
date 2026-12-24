# Backend & Frontend Setup

## Backend (FastAPI + Epitran `hin-Deva`)

From the repository root:

```powershell
# If not already created:
python -m uv venv backend\.venv
python -m uv pip install --python backend\.venv\Scripts\python.exe -r backend\requirements.txt

# Run API server on port 8000:
backend\.venv\Scripts\uvicorn.exe backend.app:app --reload --port 8000
```

Endpoints:
- `GET /api/health` — reports loaded Hindi mappings (`5,345`), inventory entries (`12,679`), Epitran `hin-Deva` status, and whether trained BPE JSONs exist in `results/tokenizers/`.
- `POST /api/tokenize` — runs Devanagari normalization (`results/normalization_95pct.csv`), Epitran `hin-Deva` IPA conversion, and (if `results/tokenizers/tokenizer_{pipeline}_100k_final_epitran.json` is present) Hugging Face BPE encoding.
- `GET /api/vocab-lookup` — searches the trained BPE vocabulary when tokenizer JSONs are present on disk.

## Frontend (React + TypeScript + Vite)

```powershell
cd frontend
npm install
npm run dev
```

To regenerate `frontend/public/data/verified_results.json` and `frontend/public/data/normalization_data.json` from the repository's CSV/JSON artifacts:

```powershell
backend\.venv\Scripts\python.exe backend\prepare_frontend_data.py
```
