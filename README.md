# Steam Traction Explainer — explainable ML app

Predicts whether a Steam game will gain **traction** (at least 20 user reviews) from 31 features known at release,
and explains each prediction with **SHAP** and **LIME**.

- **Live app:** : not yet deployed
- **Course:** Introduction to Machine Learning — Project 2 (MLOps and Explainable ML)
- **Team:** Afhaam Altaf (29056), Aun (29120), Abdul Haseeb () 

## Results at a glance

| | ROC-AUC | PR-AUC | F1 | Accuracy |
|---|---|---|---|---|
| Logistic regression (interpretable baseline) | 0.792 | 0.701 | 0.572 | 0.738 |
| **XGBoost (final model)** | **0.850** | **0.783** | **0.664** | **0.782** |

Held-out test set: 16,299 games. Model selection used 5-fold cross-validated grid search (`experiments/`).

**Explanation quality (30 random test games, probability scale):**
- **SHAP:** reconstruction error is 0. Removing SHAP's top-3 features moves the prediction 4.3× more than removing 3
  random features (median).
- **LIME:** mean fidelity R² is 0.61.
- **Agreement:** LIME–SHAP top-3 agreement is 0.22 on average; directional agreement is 1.0 where the lists overlap.
- **Cause of the disagreement:** LIME discretises the integer feature *number of developers*, which inflates its weight
  (details in Notebook 4).

## Repository structure

```
app.py                      Streamlit app (loads artifacts only; never retrains)
xai_core.py                 prediction, SHAP/LIME explanation, validation and plain-language text used by the app
requirements.txt            pinned dependencies for the app and Notebook 4
requirements-notebooks.txt  extra packages for re-running notebooks 1–4
notebooks/
  1_cleaning_features.ipynb raw games.csv -> data/cleaned.parquet (31 features + target)
  2_eda.ipynb               exploratory analysis
  3_models_tuning.ipynb     split, baseline vs random forest vs XGBoost, grid search, MLflow, test evaluation
  4_explainers.ipynb        SHAP + LIME, diagnostics, 30-game evaluation, case analysis, seed stability
data/
  cleaned.parquet           model-ready table (81,492 games)
  appid_name.parquet        game names, aligned to cleaned.parquet by row position
artifacts/                  everything the app loads
  final_model.joblib        tuned XGBoost pipeline
  shap_explainer.joblib     SHAP TreeExplainer (interventional, probability scale, 150-game background)
  lime_explainer.pkl        LIME tabular explainer (cloudpickle)
  explainer_config.json     explainer settings (scale, seeds, LIME samples)
  feature_names.json, feature_ranges.json, background.parquet, split_indices.json, meta.json
experiments/                cross-validation and grid-search results (experiment records)
evaluation/                 test results and every explanation-evaluation table and figure
docs/                       project brief
```

## Run the app locally

Requires Python 3.11 or newer (tested on 3.13).

```bash
git clone <ADD REPO URL>
cd steam-traction-xml
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL it prints (usually http://localhost:8501). Pick an example game in the sidebar, or enter your own, and
press **Predict and explain**.

## Reproduce the pipeline

1. Download the raw Steam games dataset (`games.csv`, about 400 MB) from `<ADD DATASET LINK>` and place it at
   `data/games.csv`. It is not committed because of its size.
2. `pip install -r requirements-notebooks.txt`
3. Run the notebooks in order, 1 → 4. Each saves what the next one needs:
   - **1:** `data/cleaned.parquet`
   - **3:** the model, background sample, split indices and experiment CSVs
   - **4:** both explainers and all `evaluation/` outputs

   The notebooks also run on Google Colab: Notebook 4 mounts Google Drive and uses
   `My Drive/steam-traction-xml-main` as the project folder.
4. Notebook 3 logs every run to MLflow in a local SQLite database (`mlflow.db`, not committed). To browse it, run
   `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

All randomness is seeded (`SEED = 42`). LIME resets all three of its internal random generators on every call, so the
app and Notebook 4 give identical explanations for the same game.

## Deploy (Streamlit Community Cloud)

1. Push this repository to GitHub, including `artifacts/` and `data/`.
2. Sign in at https://share.streamlit.io with GitHub, then choose **Create app**, pick this repository, branch
   `main`, and main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12 or 3.13, then deploy. Streamlit Cloud installs `requirements.txt`
   automatically; no Docker is needed.

## Basic MLOps practices

- **No retraining at inference.** The app only loads the saved artifacts in `artifacts/` and caches them in memory.
- **Pinned dependencies.** scikit-learn is fixed at 1.8.0, the version the model was pickled with.
- **Experiment tracking.** MLflow runs from Notebook 3, plus CSV exports in `experiments/`.
- **Input validation.** Impossible inputs are rejected, for example a month outside 1–12, more ticked genres than the
  genre count, or more full-audio than supported languages.
- **Drift guard.** Inputs outside the training ranges (`feature_ranges.json`) trigger a warning that the game is unlike
  the training data.

## Limitations

- The explanations show associations the model uses, not causes.
- "Traction" means at least 20 reviews, a rough proxy for engagement, not sales or quality.
- The model covers Steam games released 2018–2024 only.
- LIME's fit is moderate (R² about 0.6), and it over-weights binned count features.
- SHAP ranks beyond the top 2–3 can swap with a different background sample.

Full discussion: Notebook 4 and the project report.

## AI tools

`<Declare AI tools used, as required by the brief.>`
