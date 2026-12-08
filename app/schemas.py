"""Request and response models of the API.

FastAPI uses them to validate the input (wrong input -> HTTP 422), to convert
the output to JSON and to write the OpenAPI page at /docs.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MIN_DRIVING_AGE = 18

EXAMPLE_POLICY = {
    "driver_age": 45,
    "licence_years": 20,
    "vehicle_age": 10,
    "power": 100,
    "weight": 1200,
    "vehicle_value": 18000,
    "cylinder_capacity": 1600,
    "doors": 5,
    "length": 4.3,
    "vehicle_type": "passenger_car",
    "area": "rural",
    "second_driver": "no",
    "fuel": "diesel",
    "payment": "annual",
    "channel": "agent",
}


class PolicyIn(BaseModel):
    """One policy. The limits only stop impossible values; the training range is narrower."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_POLICY]})

    driver_age: float = Field(ge=MIN_DRIVING_AGE, le=100, description="Age of the driver in years")
    licence_years: float = Field(ge=0, le=82, description="Years since the driving licence")
    vehicle_age: float = Field(ge=0, le=70, description="Years since the first registration")
    power: float = Field(gt=0, le=600, description="Engine power (hp)")
    weight: float = Field(gt=0, le=6000, description="Vehicle weight (kg)")
    vehicle_value: float = Field(ge=0, le=500_000, description="Market value of the vehicle (EUR)")
    cylinder_capacity: float = Field(ge=0, le=9000, description="Engine size (cm³)")
    doors: int = Field(ge=0, le=6, description="Number of doors (0 for motorbikes)")
    length: float | None = Field(default=None, gt=1, le=12, description="Vehicle length (m); null if unknown")
    vehicle_type: Literal["motorbike", "van", "passenger_car"]
    area: Literal["rural", "urban"] = Field(description="urban = town over 30,000 inhabitants")
    second_driver: Literal["no", "yes"]
    fuel: Literal["petrol", "diesel", "unknown"]
    payment: Literal["annual", "half_yearly"]
    channel: Literal["agent", "broker"] = Field(description="How the policy was sold")

    @model_validator(mode="after")
    def licence_after_minimum_age(self) -> "PolicyIn":
        if self.licence_years > self.driver_age - MIN_DRIVING_AGE:
            raise ValueError(
                f"licence_years ({self.licence_years:g}) cannot be more than "
                f"driver_age - {MIN_DRIVING_AGE} ({self.driver_age - MIN_DRIVING_AGE:g})"
            )
        return self


class Factor(BaseModel):
    feature: str
    label: str
    level: str
    factor: float = Field(description="Multiplies the base frequency")


class ModelPrediction(BaseModel):
    frequency: float = Field(description="Expected number of claims in one policy year")
    base: float = Field(description="Frequency before the factors")
    factors: list[Factor]


class PredictionOut(BaseModel):
    glm: ModelPrediction
    xgboost: ModelPrediction
    xgb_vs_glm: float = Field(description="XGBoost / GLM - 1")
    warnings: list[str]


class MetaOut(BaseModel):
    data: dict
    prediction: dict
    test_metrics: dict
    fields: dict
    created_at: str
    git_commit: str | None
