import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import EXAMPLE_POLICY
from insurance_pricing import config

pytestmark = pytest.mark.skipif(
    not config.METADATA_ARTIFACT.exists(), reason="run python -m insurance_pricing.train first"
)


@pytest.fixture(scope="module")
def client():
    # "with" runs the lifespan, so the models are loaded.
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_both_models(client):
    r = client.post("/api/predict", json=EXAMPLE_POLICY)
    assert r.status_code == 200
    body = r.json()
    for model in ("glm", "xgboost"):
        assert 0 < body[model]["frequency"] < 5
        assert body[model]["factors"]
    assert body["xgb_vs_glm"] == pytest.approx(
        body["xgboost"]["frequency"] / body["glm"]["frequency"] - 1
    )


@pytest.mark.parametrize(
    "change",
    [
        {"vehicle_type": "tractor"},  # not an allowed value
        {"driver_age": 15},  # below the minimum driving age
        {"driver_age": 30, "licence_years": 20},  # licence before age 18
        {"colour": "red"},  # unknown field
    ],
)
def test_bad_input_gives_422(client, change):
    r = client.post("/api/predict", json={**EXAMPLE_POLICY, **change})
    assert r.status_code == 422


def test_missing_field_gives_422(client):
    policy = {k: v for k, v in EXAMPLE_POLICY.items() if k != "power"}
    assert client.post("/api/predict", json=policy).status_code == 422


def test_meta_has_fields_and_metrics(client):
    body = client.get("/api/meta").json()
    assert body["fields"]["Power"]["api_name"] == "power"
    assert {"glm", "xgboost"} <= set(body["test_metrics"])


def test_home_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
