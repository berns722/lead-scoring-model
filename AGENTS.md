# AGENTS.md — lead-scoring-model

A machine-learning pipeline that scores leads by conversion probability (Decision Tree /
Random Forest / Gradient Boosting; GB selected on test recall and the smallest train/test gap).
Ships a live Streamlit scorer. Python · scikit-learn · Pandas.

Part of the **ml-lab** system. Within the lab, the root `AGENTS.md` holds the lab-wide
mandate (collaborator not executor, human review gate, integrity, lean/anti-sprawl, no AI
attribution in commit messages). Follow it; the essentials are restated below so this repo
also stands alone.

## Working here
- **Run analysis:** `conda env create -f environment.yml` → `conda activate lead-scoring-model`
  → `jupyter notebook notebooks/exploration.ipynb` (re-serializes `app/models/learn_model.joblib`).
- **Run app:** `streamlit run app/streamlit_app.py`.
- **Conventions:** Python, PEP 8. Preprocessing in `src/data_preprocessing.py`; reuse
  `mllab-core` for shared EDA/eval instead of re-implementing. Keep notebooks code-sparse.
- **Structure:** `src/` · `notebooks/exploration.ipynb` · `app/` · `data/ExtraaLearn.csv`.

## Core mandate (from the lab)
- Propose changes as reviewable diffs; the human decides. Never fabricate; flag uncertainty.
- Lean over clever; edit over create; match existing style.
- Commit messages carry no AI/agent attribution.

## Session close
Before ending a session, update **STATUS.md**: what changed + the suggested next action.
