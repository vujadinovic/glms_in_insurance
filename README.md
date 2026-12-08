# Vehicle insurance pricing
! This is a rework and an improvement of a project done last year. The PDF is of last year's version. !

Claim frequency-severity modelling on motor insurance data: Poisson/NB/Gamma/Tweedie GLMs vs. XGBoost, served with FastAPI and Docker.

**Live demo:** https://freq-model.onrender.com (API docs: https://freq-model.onrender.com/docs).
The free service sleeps after 15 minutes without visitors, so the first request can take
up to a minute.

> **Note on the data.** The deployed models use a much smaller subset of the dataset
> (7,038 one-year policies) because of an unusual pattern in the claim counts.
> I am in contact with the authors of the dataset about it.

## Deployed models

A web page and a JSON API predict the expected number of claims in one policy year
from a Poisson GLM and from XGBoost (Poisson objective).

| Test set (1,399 policies) | Poisson GLM | XGBoost |
|---|---|---|
| Mean Poisson deviance (lower is better) | 1.203 | 1.197 |
| Gini (higher is better) | 0.195 | 0.194 |

The models are fitted on the train split, measured on the test split, and then
refitted on all 7,038 policies with the same settings for the deployment.

### Architecture

```
browser ── GET  /              web page (app/static: HTML, CSS, JS)
        ── GET  /api/meta      input ranges, defaults, test metrics
        ── POST /api/predict   frequency + factor breakdown of both models
        ── GET  /health, /docs
                 │
         FastAPI (app/main.py) ── Pydantic validation (app/schemas.py)
                 │ loads the models once at start-up
         FrequencyPredictor (src/insurance_pricing/predict.py)
                 │
         artifacts/  glm.json · xgb_model.json · metadata.json
                 ▲
         python -m insurance_pricing.train   (offline, from the processed data)
```

- The GLM is exported as plain numbers (bin edges, levels, coefficients), so the
  API does not need statsmodels.
- XGBoost is saved in its native JSON format.
- `tests/test_predict.py` checks that the API code gives the same predictions as
  statsmodels and XGBoost at training time (train/serve parity).

### Run it

```bash
# 1. Export the models (needs data/processed/single_year_records.parquet)
python -m insurance_pricing.train

# 2. Tests
pytest

# 3. Local server -> http://localhost:8000 and http://localhost:8000/docs
uvicorn app.main:app --reload

# 4. Docker
docker build -t freq-model .
docker run --rm -p 7860:7860 freq-model     # -> http://localhost:7860
```

Example request:

```bash
curl -X POST http://localhost:7860/api/predict -H "Content-Type: application/json" -d '{
  "driver_age": 45, "licence_years": 20, "vehicle_age": 10, "power": 100,
  "weight": 1200, "vehicle_value": 18000, "cylinder_capacity": 1600, "doors": 5,
  "length": 4.3, "vehicle_type": "passenger_car", "area": "rural",
  "second_driver": "no", "fuel": "diesel", "payment": "annual", "channel": "agent"}'
```

### Deployment

`.github/workflows/ci.yml` runs the tests, builds the image and starts it.
`render.yaml` describes the Render web service (Docker, free plan): Render builds the
same `Dockerfile` and deploys a commit on `main` only after these checks pass. The
server listens on `$PORT` (default 7860). No secrets are needed in GitHub.

## Data

Segura-Gisbert, J., Lledó, J., Pavía, J. M. (2024). *Dataset of an actual motor
vehicle insurance portfolio.* European Actuarial Journal 15, 241–253 (published online 2024). https://doi.org/10.1007/s13385-024-00398-0
