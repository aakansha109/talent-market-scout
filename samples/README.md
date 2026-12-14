# Sample Runs (`samples/`)

Generate the two required sample runs once you have configured `GEMINI_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in `.env`:

## 1. Clear request (`"Data Analyst, Bangalore"`)
```bash
.venv\Scripts\python.exe -m backend.cli --role "Data Analyst" --location "Bangalore" --no-plan-approval --out-dir samples/clear_data_analyst_bangalore
```
Expected behavior: Skips the Step 2 clarifying pause (`questions_asked: []`), fetches live Indian Adzuna postings, normalizes pay in INR/year, and writes `brief.json`, `brief.md`, and `run_log.json`.

## 2. Ambiguous request (`"Engineer, Texas"`)
```bash
.venv\Scripts\python.exe -m backend.cli --role "Engineer" --location "Texas" --no-plan-approval --out-dir samples/ambiguous_engineer_texas
```
Expected behavior: Pauses at Step 2 (`interrupt()`), asks 1–3 targeted questions (discipline, city vs statewide, seniority), resumes via `Command(resume=...)`, fetches live US Adzuna postings, and writes `brief.json`, `brief.md`, and `run_log.json`.
