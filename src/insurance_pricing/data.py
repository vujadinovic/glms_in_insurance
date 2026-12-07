from pathlib import Path

import numpy as np
import pandas as pd

from insurance_pricing import config


def load_raw(path: Path = config.RAW_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, sep=config.CSV_SEPARATOR)
    for col in config.DATE_COLS:
        df[col] = pd.to_datetime(df[col], format=config.DATE_FORMAT, errors="coerce")
    return df


def _years_between(start: pd.Series, end: pd.Series) -> pd.Series:
    return (end - start).dt.days / config.DAYS_PER_YEAR


def compute_exposure(df: pd.DataFrame) -> pd.Series:
    """Years from the period start to the first of: next renewal, lapse, end of data.

    A policy that lapses on or before its period start has exposure 0.
    """
    start = df[config.PERIOD_START_COL]
    end = df[config.PERIOD_END_COL]
    lapse = df[config.LAPSE_DATE_COL]

    end = end.where(~(lapse.notna() & (lapse < end)), lapse)
    end = end.where(end < config.OBSERVATION_END, config.OBSERVATION_END)

    exposure = _years_between(start, end)
    return exposure.clip(lower=0.0, upper=1.0)


def _months_between(start: pd.Timestamp, dates: pd.Series) -> pd.Series:
    return (dates.dt.year - start.year) * 12 + (dates.dt.month - start.month)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    start = df[config.PERIOD_START_COL]
    df[config.EXPOSURE_COL] = compute_exposure(df)
    df[config.DRIVER_AGE_COL] = _years_between(df["Date_birth"], start)
    df[config.LICENCE_YEARS_COL] = _years_between(df["Date_driving_licence"], start)
    df[config.VEHICLE_AGE_COL] = start.dt.year - df["Year_matriculation"]
    df[config.RENEWAL_YEAR_COL] = start.dt.year
    df[config.NEW_BUSINESS_COL] = (df["Date_start_contract"] == start).astype(int)
    df[config.START_MONTH_COL] = _months_between(config.PERIOD_START_MIN, start)
    return df


def anomaly_report(df: pd.DataFrame) -> pd.Series:
    age = df[config.DRIVER_AGE_COL]
    licence = df[config.LICENCE_YEARS_COL]
    vehicle_age = df[config.VEHICLE_AGE_COL]
    return pd.Series(
        {
            "driver_age_below_18": int((age < config.MIN_DRIVING_AGE).sum()),
            "licence_years_negative": int((licence < 0).sum()),
            "licence_before_18": int((licence > age - config.MIN_DRIVING_AGE).sum()),
            "vehicle_age_negative": int((vehicle_age < 0).sum()),
            "missing_dates": int(
                df[[config.PERIOD_START_COL, "Date_birth", "Date_driving_licence"]]
                .isna()
                .any(axis=1)
                .sum()
            ),
        }
    )


def fix_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    max_licence = (df[config.DRIVER_AGE_COL] - config.MIN_DRIVING_AGE).clip(lower=0)
    df[config.LICENCE_YEARS_COL] = np.minimum(
        df[config.LICENCE_YEARS_COL].clip(lower=0), max_licence
    )
    df[config.VEHICLE_AGE_COL] = df[config.VEHICLE_AGE_COL].clip(lower=0)
    return df


def keep_first_record(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the earliest row of each ID.

    N_claims_year of a row counts claims from its period start to the end of
    the policy or the data, so it covers several policy years when the ID has
    later rows. select_period then keeps only first rows that are the only row
    of their ID.
    """
    order = df.sort_values([config.ID_COL, config.PERIOD_START_COL], kind="stable")
    return order.drop_duplicates(config.ID_COL, keep="first").reset_index(drop=True)


def select_period(df: pd.DataFrame) -> pd.DataFrame:
    start = df[config.PERIOD_START_COL]
    keep = (start >= config.PERIOD_START_MIN) & (start <= config.PERIOD_START_MAX)
    return df[keep].reset_index(drop=True)


def drop_zero_exposure(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose policy lapsed on or before the period start."""
    return df[df[config.EXPOSURE_COL] > 0].reset_index(drop=True)


def drop_out_of_scope(
    df: pd.DataFrame, levels: dict[str, list] = config.OUT_OF_SCOPE_LEVELS
) -> pd.DataFrame:
    """Drop rows whose level is outside the scope of the models.

    Call it after split.assign_split and split.assign_folds: both shuffle the
    IDs that are present, so dropping rows before them changes the split.
    """
    keep = pd.Series(True, index=df.index)
    for col, values in levels.items():
        keep &= ~df[col].isin(values)
    return df[keep].reset_index(drop=True)


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    raw_date_cols = [c for c in config.DATE_COLS if c != config.PERIOD_START_COL]
    to_drop = set(config.DROPPED_COLUMNS) | set(raw_date_cols) | {"Year_matriculation"}
    return df.drop(columns=[c for c in to_drop if c in df.columns])


def build_dataset(path: Path = config.RAW_FILE) -> pd.DataFrame:
    df = load_raw(path)
    df = keep_first_record(df)
    df = select_period(df)
    df = add_derived_features(df)
    df = drop_zero_exposure(df)
    df = fix_anomalies(df)
    df = drop_unused_columns(df)
    return df.reset_index(drop=True)


def add_row_index(df: pd.DataFrame) -> pd.DataFrame:
    """Order rows by ID and period start; row_index k = 0 for the first row of an ID."""
    df = df.sort_values([config.ID_COL, config.PERIOD_START_COL], kind="stable").reset_index(drop=True)
    df[config.ROW_INDEX_COL] = df.groupby(config.ID_COL).cumcount()
    return df


def add_single_year_claims(df: pd.DataFrame) -> pd.DataFrame:
    """Option B: claims of one policy year by differencing, c(k) = N(k) - N(k+1).

    N(k) counts claims from the start of row k to the end of the policy or the
    data, so the difference of two rows is the count of the earlier year. The
    last row of an ID keeps N. Rows with N(k) = 0 get c = 0. Rows with
    0 < N(k) <= N(k+1) do not fit this reading and are removed.
    Needs add_row_index first.
    """
    df = df.copy()
    raw = df[config.N_CLAIMS_COL]
    next_raw = df.groupby(config.ID_COL)[config.N_CLAIMS_COL].shift(-1)
    has_next = next_raw.notna()
    next_raw = next_raw.fillna(0)

    df[config.N_CLAIMS_RAW_COL] = raw
    df[config.N_CLAIMS_COL] = np.where(raw == 0, 0, raw - next_raw).astype(int)
    bad = has_next & (raw > 0) & (raw <= next_raw)
    return df[~bad].reset_index(drop=True)


def select_period_b(df: pd.DataFrame) -> pd.DataFrame:
    return df[df[config.PERIOD_START_COL] <= config.PERIOD_START_MAX].reset_index(drop=True)


def build_dataset_b(path: Path = config.RAW_FILE) -> pd.DataFrame:
    df = load_raw(path)
    df = add_row_index(df)
    df = add_single_year_claims(df)
    df = select_period_b(df)
    df = add_derived_features(df)
    df = drop_zero_exposure(df)
    df = fix_anomalies(df)
    df = drop_unused_columns(df)
    return df.reset_index(drop=True)


def save_processed(df: pd.DataFrame, path: Path = config.PROCESSED_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_processed(path: Path = config.PROCESSED_FILE) -> pd.DataFrame:
    return pd.read_parquet(path)