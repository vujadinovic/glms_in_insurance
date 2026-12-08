"""Train/serve parity: the API code must give the same numbers as the training code.

artifacts/parity_cases.json holds rows and the predictions of statsmodels and
xgboost at training time (train.py). FrequencyPredictor reads only the exported
artifacts, so a mismatch means a bug in export, loading or preprocessing.
"""

import json

import numpy as np
import pandas as pd
import pytest

from insurance_pricing import config, predict
from insurance_pricing.preprocessing import GLMPreprocessor

pytestmark = pytest.mark.skipif(
    not config.PARITY_ARTIFACT.exists(), reason="run python -m insurance_pricing.train first"
)


@pytest.fixture(scope="module")
def predictor():
    return predict.FrequencyPredictor.load()


@pytest.fixture(scope="module")
def cases():
    return json.loads(config.PARITY_ARTIFACT.read_text())


EXAMPLE_POLICY = {
    "driver_age": 45.0,
    "licence_years": 20.0,
    "vehicle_age": 10.0,
    "power": 100.0,
    "weight": 1200.0,
    "vehicle_value": 18000.0,
    "cylinder_capacity": 1600.0,
    "doors": 5,
    "length": 4.3,
    "vehicle_type": "passenger_car",
    "area": "rural",
    "second_driver": "no",
    "fuel": "diesel",
    "payment": "annual",
    "channel": "agent",
}


@pytest.mark.parametrize("model", ["glm", "xgboost"])
def test_predictor_matches_training_libraries(predictor, cases, model):
    df = predict.to_frame(cases["rows"])
    got = predictor.expected_claims(df)[model]
    expected = np.array(cases["expected_claims"][model])
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_preprocessor_round_trip_gives_same_design_matrix(predictor, cases):
    df = predict.to_frame(cases["rows"])
    copy = GLMPreprocessor.from_dict(json.loads(json.dumps(predictor.glm_prep.to_dict())))
    pd.testing.assert_frame_equal(copy.transform(df), predictor.glm_prep.transform(df))


@pytest.mark.parametrize("model", ["glm", "xgboost"])
def test_factors_multiply_to_the_prediction(predictor, model):
    out = predictor.predict(EXAMPLE_POLICY)[model]
    product = out["base"] * np.prod([f["factor"] for f in out["factors"]])
    assert out["frequency"] > 0
    assert product == pytest.approx(out["frequency"], rel=1e-5)


def test_predict_uses_one_year_and_start_month_zero(predictor):
    row = predict.policy_to_row(EXAMPLE_POLICY)
    row[config.EXPOSURE_COL] = 1.0
    row[config.START_MONTH_COL] = 0
    df = predict.to_frame([row])
    out = predictor.predict(EXAMPLE_POLICY)
    assert out["glm"]["frequency"] == pytest.approx(predictor.glm_rate(df)[0])
    assert out["xgboost"]["frequency"] == pytest.approx(float(predictor.xgb_rate(df)[0]))


def test_unknown_fuel_and_missing_length_are_accepted(predictor):
    policy = {**EXAMPLE_POLICY, "fuel": "unknown", "length": None}
    out = predictor.predict(policy)
    assert np.isfinite(out["glm"]["frequency"])
    assert np.isfinite(out["xgboost"]["frequency"])


def test_out_of_range_input_gives_a_warning(predictor):
    assert predictor.predict(EXAMPLE_POLICY)["warnings"] == []
    out = predictor.predict({**EXAMPLE_POLICY, "power": 450.0})
    assert any("Power" in w for w in out["warnings"])
