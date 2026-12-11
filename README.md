# Explainable Credit Risk Assessment (SHAP)

Predicts whether a loan applicant is likely to default, with model explanations from SHAP. It ships with a FastAPI backend and a small web front end ("Credit Ledger").

## Project structure

| File | Purpose |
|------|---------|
| `Credit_Risk.ipynb` | EDA, model training, threshold tuning and SHAP explanations |
| `credit_risk_dataset.csv` | Training dataset |
| `credit_risk_model.pkl` | Trained model pipeline (XGBoost / scikit-learn) |
| `best_threshold.pkl` | Tuned decision threshold for classifying high risk |
| `main.py` | FastAPI app: `POST /predict` plus the static front end |
| `static/` | Front end (HTML/CSS/JS) |
| `render.yaml` | Render.com deployment config |

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000.

## API

`POST /predict` with JSON:

```json
{
  "person_age": 25,
  "person_income": 55000,
  "person_home_ownership": "RENT",
  "person_emp_length": 3,
  "loan_intent": "EDUCATION",
  "loan_grade": "B",
  "loan_amnt": 10000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.18,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 4
}
```

It returns `default_probability`, `default_prediction`, `threshold`, and `Result` ("High Risk" / "Low Risk").

## Deploy

`render.yaml` deploys the app to Render as a free Python web service.
