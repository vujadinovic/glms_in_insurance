"""Fit the final models and export them for the API.

Run from the project root:  python -m insurance_pricing.train

Steps:
1. Fit both models on the train split and measure them on the test split
   (the same numbers as notebook 06). These metrics go into metadata.json.
2. Fit both models again on all in-scope rows (train + test) with the same
   settings. These are the models that the API serves.
3. Write glm.json, xgb_model.json, metadata.json and parity_cases.json.
"""

import json
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import statsmodels
import xgboost as xgb

from insurance_pricing import config, data, metrics, models, predict, split
from insurance_pricing.preprocessing import GLMPreprocessor

N_PARITY_CASES = 50


def load_modelling_data() -> pd.DataFrame:
    """Option A rows with the train/test label. Same order of steps as notebook 06."""
    df = split.assign_split(data.load_processed())
    return data.drop_out_of_scope(df)


def fit_glm(df: pd.DataFrame) -> tuple[GLMPreprocessor, models.PoissonGLM]:
    prep = GLMPreprocessor().fit(df)
    glm = models.PoissonGLM().fit(prep.transform(df), df)
    return prep, glm


def xgb_features() -> list[str]:
    return config.XGB_NUMERIC_FEATURES + config.XGB_CATEGORICAL_FEATURES


def xgb_categories(df: pd.DataFrame) -> dict[str, list]:
    return {
        col: sorted(df[col].dropna().unique().tolist()) for col in config.XGB_CATEGORICAL_FEATURES
    }


def fit_xgb(df: pd.DataFrame, categories: dict[str, list]) -> xgb.Booster:
    exposure = df[config.EXPOSURE_COL]
    dm = xgb.DMatrix(
        predict.xgb_frame(df, xgb_features(), categories),
        label=df[config.N_CLAIMS_COL] / exposure,
        weight=exposure,
        enable_categorical=True,
    )
    return xgb.train(config.XGB_PARAMS, dm, num_boost_round=config.XGB_N_ROUNDS)


def xgb_expected_claims(booster, df, categories) -> np.ndarray:
    dm = xgb.DMatrix(predict.xgb_frame(df, xgb_features(), categories), enable_categorical=True)
    return booster.predict(dm) * df[config.EXPOSURE_COL].to_numpy()


def test_metrics(df: pd.DataFrame) -> dict:
    train = split.get_split(df, "train")
    test = split.get_split(df, "test")
    prep, glm = fit_glm(train)
    categories = xgb_categories(train)
    booster = fit_xgb(train, categories)

    y = test[config.N_CLAIMS_COL].to_numpy()
    e = test[config.EXPOSURE_COL].to_numpy()
    mu = {
        "glm": glm.predict(prep.transform(test), test),
        "xgboost": xgb_expected_claims(booster, test, categories),
    }
    base = models.base_rate(train)
    out = {name: metrics.frequency_metrics(y, m, e, base_rate=base) for name, m in mu.items()}
    out["n_test_rows"] = int(len(test))
    out["n_test_claims"] = int(y.sum())
    return out


def field_summary(df: pd.DataFrame) -> dict:
    """Ranges for the form and for out-of-range warnings, plus default values."""
    weights = df[config.EXPOSURE_COL]
    fields = {}
    for col in config.POLICY_COLUMNS:
        if col in config.CATEGORY_CODES:
            codes = config.CATEGORY_CODES[col]
            values = df[col].astype(object).where(df[col].notna(), None)
            share = weights.groupby(values.map(str)).sum() / weights.sum()
            options = {word: float(share.get(str(code), 0.0)) for word, code in codes.items()}
            options = {w: s for w, s in options.items() if s > 0}
            fields[col] = {
                "kind": "category",
                "api_name": predict.COLUMN_TO_API[col],
                "label": config.FEATURE_LABELS[col],
                "options": options,
                "default": max(options, key=options.get),
            }
        else:
            x = df[col].dropna()
            q = x.quantile([0.0, 0.01, 0.5, 0.99, 1.0]).to_numpy()
            fields[col] = {
                "kind": "numeric",
                "api_name": predict.COLUMN_TO_API[col],
                "label": config.FEATURE_LABELS[col],
                "min": float(q[0]),
                "p01": float(q[1]),
                "median": float(q[2]),
                "p99": float(q[3]),
                "max": float(q[4]),
                "missing_share": float(df[col].isna().mean()),
            }
    return fields


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parity_cases(df, prep, glm, booster, categories) -> dict:
    """Rows and the predictions of the training libraries, for tests/test_predict.py."""
    sample = df.sample(N_PARITY_CASES, random_state=config.SEED)
    cols = config.POLICY_COLUMNS + [config.EXPOSURE_COL, config.START_MONTH_COL]
    rows = sample[cols].astype(object).where(sample[cols].notna(), None)
    return {
        "rows": rows.to_dict(orient="records"),
        "expected_claims": {
            "glm": glm.predict(prep.transform(sample), sample).tolist(),
            "xgboost": xgb_expected_claims(booster, sample, categories).tolist(),
        },
    }


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)}")


def write_json(path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default, allow_nan=False))


def main() -> None:
    df = load_modelling_data()

    print("Fitting on train, measuring on test ...")
    held_out = test_metrics(df)

    print(f"Fitting final models on all {len(df)} in-scope rows ...")
    prep, glm = fit_glm(df)
    categories = xgb_categories(df)
    booster = fit_xgb(df, categories)

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(
        config.GLM_ARTIFACT,
        {"preprocessor": prep.to_dict(), "coefficients": glm.result_.params.to_dict()},
    )
    booster.save_model(config.XGB_ARTIFACT)

    claims = int(df[config.N_CLAIMS_COL].sum())
    exposure = float(df[config.EXPOSURE_COL].sum())
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "statsmodels": statsmodels.__version__,
            "xgboost": xgb.__version__,
        },
        "data": {
            "rows": int(len(df)),
            "claims": claims,
            "exposure_years": exposure,
            "frequency": claims / exposure,
            "period_start_min": str(config.PERIOD_START_MIN.date()),
            "period_start_max": str(config.PERIOD_START_MAX.date()),
            "out_of_scope": config.OUT_OF_SCOPE_LEVELS,
        },
        "prediction": {
            "exposure_years": config.PREDICTION_EXPOSURE,
            "start_month": config.PREDICTION_START_MONTH,
        },
        "glm": {"n_parameters": len(prep.feature_names_), "n_bins": config.N_BINS},
        "xgboost": {
            "features": xgb_features(),
            "categories": categories,
            "params": config.XGB_PARAMS,
            "n_rounds": config.XGB_N_ROUNDS,
        },
        "test_metrics": held_out,
        "fields": field_summary(df),
    }
    write_json(config.METADATA_ARTIFACT, metadata)
    write_json(config.PARITY_ARTIFACT, parity_cases(df, prep, glm, booster, categories))

    for name in ("glm", "xgboost"):
        m = held_out[name]
        print(f"  test {name:8s} mean deviance {m['mean_deviance']:.4f}  Gini {m['gini']:.4f}")
    print(f"Artifacts written to {config.ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
