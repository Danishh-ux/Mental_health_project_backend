import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from encoding import FEATURE_ORDER, encode_answers  # noqa: E402
from main import SurveyAnswers, app, get_model  # noqa: E402

client = TestClient(app)

ANSWERS = {
    "age": 29, "gender": "female", "us_resident": True, "family_history": True, "self_employed": False,
    "work_interfere": "sometimes", "company_size": "26-100", "benefits": "yes", "wellness_program": "no",
    "seek_help": "dont_know", "anonymity": "yes", "leave": "somewhat_easy", "care_options": "yes",
    "phys_health_consequence": "no",
}
LEGACY = {
    "Age": 29, "gender_numeric": 0, "us_resident": 1, "family_history_num": 1, "self_employed_num": 0,
    "work_interfere_ordered": 2, "no_employees_ordered": 2, "benefits_num": 2, "wellness_program_num": 0,
    "seek_help_num": 1, "anonymity_num": 2, "leave_ordered": 3, "care_options_numeric": 2,
    "phys_health_consequence_num": 0,
}


def test_health_and_root():
    assert client.get("/").json()["status"] == "ok"
    assert client.get("/health").json()["status"] == "healthy"


def test_feature_order_matches_trained_model():
    assert list(get_model().feature_names_in_) == FEATURE_ORDER


def test_encoding_matches_training_notebook():
    row = encode_answers(SurveyAnswers(**ANSWERS)).iloc[0]
    assert row["gender_numeric"] == 1
    assert row["work_interfere_ordered"] == 3
    assert row["no_employees_num"] == 63.0
    assert row["benefits_num"] == 1 and row["seek_help_num"] == 0
    assert row["leave_ordered"] == 3
    assert row["care_options_numeric"] == 2


def test_v2_predict_returns_probability():
    body = client.post("/v2/predict", json=ANSWERS).json()
    assert body["needs_treatment"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["needs_treatment"] == int(body["probability"] >= 0.5)


def test_legacy_frontend_payload_gives_same_result_as_v2():
    assert client.post("/predict", json=LEGACY).json() == client.post("/v2/predict", json=ANSWERS).json()


@pytest.mark.parametrize("bad", [{"age": 5}, {"gender": "robot"}, {"company_size": "huge"}, {"leave": "maybe"}])
def test_invalid_input_rejected(bad):
    assert client.post("/v2/predict", json={**ANSWERS, **bad}).status_code == 422


def test_legacy_out_of_range_rejected():
    assert client.post("/predict", json={**LEGACY, "benefits_num": 7}).status_code == 422


def test_model_info_lists_importances():
    info = client.get("/model-info").json()
    assert set(info["feature_importance"]) == set(FEATURE_ORDER)
    assert abs(sum(info["feature_importance"].values()) - 1) < 0.01


def test_model_accuracy_on_held_out_split():
    data = Path(__file__).resolve().parents[1] / "data" / "mental_health_cleaned.csv"
    if not data.exists():
        pytest.skip("dataset not available")
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(data)
    _, x_test, _, y_test = train_test_split(df[FEATURE_ORDER], df["treatment_numeric"], test_size=0.2,
                                            random_state=42)
    assert (get_model().predict(x_test) == y_test).mean() >= 0.8
