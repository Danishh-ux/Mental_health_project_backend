# Mental Health Treatment Prediction – API

FastAPI service that predicts whether a tech worker is likely to seek mental health treatment, using a **Random Forest** trained on the [OSMI Mental Health in Tech Survey](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey) (CC BY-SA 4.0).

**Live demo:** [mental-health-project-frontend-jet.vercel.app](https://mental-health-project-frontend-jet.vercel.app) · **Frontend repo:** [Mental_health_project_frontend](https://github.com/Danishh-ux/Mental_health_project_frontend) · **Hosted on:** Hugging Face Spaces (Docker)

## Results

Trained on 1,250 cleaned survey responses (balanced: 631 treatment / 619 no treatment), evaluated on a held-out 20% split.

| Model | Test accuracy | F1 | ROC-AUC | 5-fold CV accuracy |
|---|:-:|:-:|:-:|:-:|
| **Random Forest (deployed)** | **82.8%** | **0.841** | **0.900** | 82.0% ± 2.4% |
| Logistic Regression | 82.4% | 0.841 | 0.887 | 82.1% ± 1.8% |
| Decision Tree | 71.2% | 0.717 | 0.715 | 74.6% ± 3.4% |

The strongest predictors are how much mental health **interferes with work** (39% of importance), **age**, **family history**, **company size** and awareness of **care options**.

## API

Interactive docs at `/docs` once the server is running.

| Method | Path | Description |
|---|---|---|
| `POST` | `/v2/predict` | Predict from readable survey answers |
| `POST` | `/predict` | Same prediction using the numeric codes the web frontend sends |
| `GET` | `/model-info` | Model type, test accuracy and feature importance |
| `GET` | `/health` | Health check (also loads the model) |

```bash
curl -X POST http://localhost:7860/v2/predict -H "Content-Type: application/json" -d '{
  "age": 29, "gender": "female", "us_resident": true, "family_history": true, "self_employed": false,
  "work_interfere": "sometimes", "company_size": "26-100", "benefits": "yes", "wellness_program": "no",
  "seek_help": "dont_know", "anonymity": "yes", "leave": "somewhat_easy", "care_options": "yes",
  "phys_health_consequence": "no"
}'
```
```json
{"needs_treatment": 1, "probability": 0.98, "label": "Likely to seek treatment", "model_version": "1.1.0"}
```

All inputs are validated (allowed values and ranges); invalid requests return `422` with a clear error.

## How it works

1. **Data cleaning** (`notebooks/training.ipynb`): normalised free-text gender, imputed missing values, converted company-size ranges to numbers, and encoded the Yes/No/Don't-know and ordinal answers.
2. **Training** (`train.py`): compares Logistic Regression, Decision Tree and Random Forest on the same split with 5-fold cross-validation, then saves the Random Forest and `reports/metrics.json`. It reproduces the deployed model exactly.
3. **Serving** (`main.py`, `encoding.py`): turns survey answers into the exact feature encoding and column order the model was trained on, then returns the class plus its probability.

### Bug fixed in v1.1

The first version passed features to the model as a raw array in a different order from training, and the web form used different codes for gender, company size, medical leave, work interference and the yes/no questions. About 13% of predictions changed as a result. v1.1 encodes answers explicitly in `encoding.py` and has tests that check the feature order and every encoding against the training data.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn main:app --reload --port 7860
pytest                          # 12 tests
python train.py                 # retrain and regenerate reports/metrics.json
```

With Docker:

```bash
docker build -t mental-health-api .
docker run -p 7860:7860 mental-health-api
```

## Project structure

```
main.py                    FastAPI app and endpoints
encoding.py                Survey answer -> model feature encoding
train.py                   Reproducible training and model comparison
mental_health_model.pkl    Trained Random Forest
data/                      Cleaned dataset
notebooks/training.ipynb   Data cleaning and exploration
reports/metrics.json       Evaluation results
tests/                     pytest suite
Dockerfile                 Hugging Face Spaces / container deployment
```

## Disclaimer

Educational project. Predictions describe patterns in a 2014 survey and are **not** a medical or psychological assessment.
