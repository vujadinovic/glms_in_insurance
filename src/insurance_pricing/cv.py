"""K-fold cross-validation on the train set.

Folds come from split.assign_folds, so all rows of one ID are in one fold.
"""

from typing import Callable

import numpy as np
import pandas as pd

from insurance_pricing import config, metrics, models, preprocessing

FitPredict = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def out_of_fold(df: pd.DataFrame, fit_predict: FitPredict) -> np.ndarray:
    """Predicted claims for every row, from a model fitted without its fold."""
    oof = np.full(len(df), np.nan)
    folds = df[config.FOLD_COL].to_numpy()
    for fold in np.unique(folds):
        hold = folds == fold
        oof[hold] = fit_predict(df[~hold], df[hold])
    return oof


def fold_metrics(df: pd.DataFrame, fit_predict: FitPredict) -> pd.DataFrame:
    """Metrics on each held-out fold. The base rate for D2 comes from the other folds."""
    rows = {}
    folds = df[config.FOLD_COL].to_numpy()
    for fold in np.unique(folds):
        hold = folds == fold
        fit_part, hold_part = df[~hold], df[hold]
        mu = fit_predict(fit_part, hold_part)
        rows[fold] = metrics.frequency_metrics(
            hold_part[config.N_CLAIMS_COL],
            mu,
            hold_part[config.EXPOSURE_COL],
            base_rate=models.base_rate(fit_part),
        )
    return pd.DataFrame(rows).T.rename_axis("fold")


def summarize(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean and standard error over folds, one row per model."""
    out = {}
    for name, t in tables.items():
        se = t.std(ddof=1) / np.sqrt(len(t))
        out[name] = pd.concat([t.mean(), se.add_suffix("_se")])
    return pd.DataFrame(out).T


def model_fit_predict(
    make_model: Callable[[], object] = models.PoissonGLM,
    binned_features: list[str] = config.GLM_BINNED_FEATURES,
    categorical_features: list[str] = config.GLM_CATEGORICAL_FEATURES,
    n_bins: int = config.N_BINS,
    linear_features: list[str] = config.GLM_LINEAR_FEATURES,
) -> FitPredict:
    """Fit GLMPreprocessor and a model from models.py on one part, predict the other."""

    def fit_predict(fit_part: pd.DataFrame, hold_part: pd.DataFrame) -> np.ndarray:
        prep = preprocessing.GLMPreprocessor(
            binned_features, categorical_features, n_bins, linear_features
        )
        X_fit = prep.fit_transform(fit_part)
        model = make_model().fit(X_fit, fit_part)
        return model.predict(prep.transform(hold_part), hold_part)

    return fit_predict


