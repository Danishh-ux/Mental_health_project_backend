from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from encoding import (FEATURE_ORDER, CompanySize, Gender, Leave, WorkInterfere, YesNoMaybe, YesNoUnsure,
                      encode_answers, legacy_to_answers)

MODEL_PATH = Path(__file__).resolve().parent / "mental_health_model.pkl"
MODEL_VERSION = "1.1.0"
TEST_ACCURACY = 0.828

app = FastAPI(
    title="Mental Health Treatment Prediction API",
    description="Predicts whether a tech worker is likely to seek mental health treatment, "
                "using a Random Forest trained on the OSMI Mental Health in Tech survey.",
    version=MODEL_VERSION,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(MODEL_PATH)


class SurveyAnswers(BaseModel):
    age: int = Field(..., ge=18, le=100, examples=[28])
    gender: Gender
    us_resident: bool
    family_history: bool
    self_employed: bool
    work_interfere: WorkInterfere
    company_size: CompanySize
    benefits: YesNoUnsure
    wellness_program: YesNoUnsure
    seek_help: YesNoUnsure
    anonymity: YesNoUnsure
    leave: Leave
    care_options: YesNoUnsure
    phys_health_consequence: YesNoMaybe


class LegacyInput(BaseModel):
    Age: int = Field(..., ge=18, le=100)
    work_interfere_ordered: int = Field(..., ge=0, le=4)
    us_resident: int = Field(..., ge=0, le=1)
    benefits_num: int = Field(..., ge=0, le=2)
    wellness_program_num: int = Field(..., ge=0, le=2)
    seek_help_num: int = Field(..., ge=0, le=2)
    anonymity_num: int = Field(..., ge=0, le=2)
    leave_ordered: int = Field(..., ge=0, le=4)
    no_employees_ordered: float = Field(..., ge=0, le=5)
    family_history_num: int = Field(..., ge=0, le=1)
    self_employed_num: int = Field(..., ge=0, le=1)
    gender_numeric: int = Field(..., ge=0, le=2)
    care_options_numeric: int = Field(..., ge=0, le=2)
    phys_health_consequence_num: int = Field(..., ge=0, le=2)


class Prediction(BaseModel):
    needs_treatment: int
    probability: float
    label: str
    model_version: str


def run_prediction(answers: SurveyAnswers) -> Prediction:
    model = get_model()
    features = encode_answers(answers)
    probability = float(model.predict_proba(features)[0][list(model.classes_).index(1)])
    needs = int(probability >= 0.5)
    return Prediction(
        needs_treatment=needs,
        probability=round(probability, 4),
        label="Likely to seek treatment" if needs else "Unlikely to seek treatment",
        model_version=MODEL_VERSION,
    )


@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}


@app.get("/health")
def health():
    get_model()
    return {"status": "healthy", "model_version": MODEL_VERSION}


@app.get("/model-info")
def model_info():
    model = get_model()
    importances = sorted(zip(FEATURE_ORDER, model.feature_importances_), key=lambda x: -x[1])
    return {
        "model": type(model).__name__,
        "n_estimators": model.n_estimators,
        "test_accuracy": TEST_ACCURACY,
        "features": FEATURE_ORDER,
        "feature_importance": {name: round(float(value), 4) for name, value in importances},
    }


@app.post("/v2/predict", response_model=Prediction)
def predict(answers: SurveyAnswers):
    return run_prediction(answers)


@app.post("/predict", response_model=Prediction)
def predict_legacy(data: LegacyInput):
    return run_prediction(SurveyAnswers(**legacy_to_answers(data)))
