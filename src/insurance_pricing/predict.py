"""Load the exported models and predict the yearly claim frequency of a policy.

This module runs inside the API. It uses only numpy, pandas and xgboost: the GLM
is stored as plain numbers (glm.json), so statsmodels is not needed to serve it.
train.py writes the artifacts that this module reads.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from insurance_pricing import config
from insurance_pricing.preprocessing import GLMPreprocessor

# Names in the public API -> columns of the dataset.
API_TO_COLUMN = {
    "driver_age": config.DRIVER_AGE_COL,
    "licence_years": config.LICENCE_YEARS_COL,
    "vehicle_age": config.VEHICLE_AGE_COL,
    "power": "Power",
    "weight": "Weight",
    "vehicle_value": "Value_vehicle",
    "cylinder_capacity": "Cylinder_capacity",
    "doors": "N_doors",
    "length": "Length",
    "vehicle_type": "Type_risk",
    "area": "Area",
    "second_driver": "Second_driver",
    "fuel": "Type_fuel",
    "payment": "Payment",
    "channel": "Distribution_channel",
}
COLUMN_TO_API = {col: name for name, col in API_TO_COLUMN.items()}


def policy_to_row(policy: dict) -> dict:
    """API input (words such as "van") -> one dataset row (codes such as 2)."""
    row = {}
    for name, value in policy.items():
        col = API_TO_COLUMN[name]
        codes = config.CATEGORY_CODES.get(col)
        row[col] = codes[value] if codes is not None else value
    return row


def to_frame(rows: list[dict]) -> pd.DataFrame:
    """Rows as a DataFrame with the same dtypes as the training data."""
    df = pd.DataFrame(rows)
    for col in df.columns:
        if col in config.POLICY_INT_COLUMNS:
            df[col] = df[col].astype("int64")
        elif col in config.POLICY_STR_COLUMNS:
            df[col] = df[col].astype("str").where(df[col].notna(), np.nan)
        else:
            df[col] = df[col].astype("float64")
    return df


def xgb_frame(df: pd.DataFrame, features: list[str], categories: dict[str, list]) -> pd.DataFrame:
    """XGBoost input. The category order must be the same as in training."""
    X = df[features].copy()
    for col, levels in categories.items():
        X[col] = X[col].astype(pd.CategoricalDtype(levels))
    return X


class FrequencyPredictor:
    def __init__(
        self,
        glm_prep: GLMPreprocessor,
        glm_coef: pd.Series,
        booster: xgb.Booster,
        metadata: dict,
    ):
        self.glm_prep = glm_prep
        self.glm_coef = glm_coef.reindex(glm_prep.feature_names_)
        if self.glm_coef.isna().any():
            raise ValueError("glm.json has no coefficient for some design columns")
        self.booster = booster
        self.metadata = metadata
        self.xgb_features = metadata["xgboost"]["features"]
        self.xgb_categories = metadata["xgboost"]["categories"]

    @classmethod
    def load(cls, artifacts_dir: Path = config.ARTIFACTS_DIR) -> "FrequencyPredictor":
        artifacts_dir = Path(artifacts_dir)
        glm = json.loads((artifacts_dir / config.GLM_ARTIFACT.name).read_text())
        metadata = json.loads((artifacts_dir / config.METADATA_ARTIFACT.name).read_text())
        booster = xgb.Booster()
        booster.load_model(artifacts_dir / config.XGB_ARTIFACT.name)
        return cls(
            GLMPreprocessor.from_dict(glm["preprocessor"]),
            pd.Series(glm["coefficients"], dtype=float),
            booster,
            metadata,
        )

    # --- rates for a whole DataFrame (used by the parity test) ---------------

    def glm_rate(self, df: pd.DataFrame) -> np.ndarray:
        """Claims per year: exp(X @ beta). The exposure offset is not included."""
        X = self.glm_prep.transform(df)
        return np.exp(X.to_numpy() @ self.glm_coef.to_numpy())

    def _xgb_dmatrix(self, df: pd.DataFrame) -> xgb.DMatrix:
        X = xgb_frame(df, self.xgb_features, self.xgb_categories)
        return xgb.DMatrix(X, enable_categorical=True)

    def xgb_rate(self, df: pd.DataFrame) -> np.ndarray:
        """Claims per year. The model was trained with label = claims / exposure."""
        return self.booster.predict(self._xgb_dmatrix(df))

    def expected_claims(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        exposure = df[config.EXPOSURE_COL].to_numpy()
        return {"glm": self.glm_rate(df) * exposure, "xgboost": self.xgb_rate(df) * exposure}

    # --- one policy from the API ----------------------------------------------

    def predict(self, policy: dict) -> dict:
        """Yearly claim frequency of one policy, with a factor breakdown for both models."""
        row = policy_to_row(policy)
        row[config.EXPOSURE_COL] = config.PREDICTION_EXPOSURE
        row[config.START_MONTH_COL] = config.PREDICTION_START_MONTH
        df = to_frame([row])

        glm = self._explain_glm(df)
        xgboost = self._explain_xgb(df)
        return {
            "glm": glm,
            "xgboost": xgboost,
            "xgb_vs_glm": xgboost["frequency"] / glm["frequency"] - 1.0,
            "warnings": self._range_warnings(row),
        }

    def _explain_glm(self, df: pd.DataFrame) -> dict:
        """frequency = base x product of factors. base holds the intercept and start_month."""
        x = self.glm_prep.transform(df).iloc[0]
        beta = self.glm_coef
        base_eta = beta[config.INTERCEPT_COL] + sum(
            beta[col] * x[col] for col in self.glm_prep.linear_features
        )
        levels = self.glm_prep.level_of(df).iloc[0]
        factors = []
        for col in self.glm_prep.features:
            level = levels[col]
            name = f"{col}={level}"
            coef = beta[name] if name in beta.index else 0.0
            factors.append(
                {
                    "feature": COLUMN_TO_API[col],
                    "label": config.FEATURE_LABELS[col],
                    "level": self._pretty_level(col, level),
                    "factor": float(np.exp(coef)),
                }
            )
        frequency = float(np.exp(x.to_numpy() @ beta.to_numpy()))
        return {"frequency": frequency, "base": float(np.exp(base_eta)), "factors": factors}

    def _explain_xgb(self, df: pd.DataFrame) -> dict:
        """SHAP values are additive on the log scale, so exp(SHAP) is a factor."""
        dm = self._xgb_dmatrix(df)
        contribs = self.booster.predict(dm, pred_contribs=True)[0]
        shap = dict(zip(self.xgb_features, contribs[:-1]))
        base_log = contribs[-1] + shap.pop(config.START_MONTH_COL, 0.0)
        factors = [
            {
                "feature": COLUMN_TO_API[col],
                "label": config.FEATURE_LABELS[col],
                "level": self._pretty_value(col, df[col].iloc[0]),
                "factor": float(np.exp(value)),
            }
            for col, value in shap.items()
        ]
        factors.sort(key=lambda f: abs(np.log(f["factor"])), reverse=True)
        frequency = float(self.booster.predict(dm)[0])
        return {"frequency": frequency, "base": float(np.exp(base_log)), "factors": factors}

    def _range_warnings(self, row: dict) -> list[str]:
        """Inputs outside the 1st-99th percentile of the training data."""
        out = []
        for col, field in self.metadata["fields"].items():
            if field["kind"] != "numeric" or row.get(col) is None:
                continue
            value = row[col]
            if not field["p01"] <= value <= field["p99"]:
                out.append(
                    f"{config.FEATURE_LABELS[col]} {value:g} is outside the range of 98% of the "
                    f"training data ({field['p01']:g} to {field['p99']:g}). "
                    "The prediction is an extrapolation."
                )
        return out

    def _pretty_level(self, col: str, level: str) -> str:
        if col in self.glm_prep.binned_features:
            if level == config.UNKNOWN_LEVEL:
                return "unknown"
            edges = self.glm_prep.bin_edges_[col]
            i = self.glm_prep._bin_labels(edges).index(level)
            low, high = edges[i], edges[i + 1]
            if np.isinf(low):
                return f"≤ {high:.4g}"
            if np.isinf(high):
                return f"> {low:.4g}"
            return f"{low:.4g} – {high:.4g}"
        return self._pretty_value(col, level)

    @staticmethod
    def _pretty_value(col: str, value) -> str:
        codes = config.CATEGORY_CODES.get(col)
        if codes is None:
            if pd.isna(value):
                return "unknown"
            return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
        for word, code in codes.items():
            if (code is None and (pd.isna(value) or value == config.UNKNOWN_LEVEL)) or (
                code is not None and str(code) == str(value)
            ):
                return word.replace("_", " ")
        return str(value)
