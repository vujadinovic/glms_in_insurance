from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RAW_FILE = RAW_DIR / "Motor vehicle insurance data.csv"
PROCESSED_FILE = PROCESSED_DIR / "single_year_records.parquet"

CSV_SEPARATOR = ";"
DATE_FORMAT = "%d/%m/%Y"

SEED = 11231
SPLIT_FRACTIONS = {"train": 0.8, "test": 0.2}
SPLIT_COL = "split"
N_FOLDS = 5
FOLD_COL = "fold"

# Last renewal and last contract start in the data (no rows in December 2018).
OBSERVATION_END = pd.Timestamp("2018-11-30")
# Option A: first row of an ID whose period starts in this window. Every such ID
# has one row only, so N_claims_year counts the claims of that one period.
PERIOD_START_MIN = pd.Timestamp("2017-12-01")
PERIOD_START_MAX = pd.Timestamp("2018-06-30")
DAYS_PER_YEAR = 365.0
MIN_DRIVING_AGE = 18

ID_COL = "ID"
N_CLAIMS_COL = "N_claims_year"
COST_CLAIMS_COL = "Cost_claims_year"
EXPOSURE_COL = "exposure"

DATE_COLS = [
    "Date_start_contract",
    "Date_last_renewal",
    "Date_next_renewal",
    "Date_birth",
    "Date_driving_licence",
    "Date_lapse",
]

PERIOD_START_COL = "Date_last_renewal"
PERIOD_END_COL = "Date_next_renewal"
LAPSE_DATE_COL = "Date_lapse"

DRIVER_AGE_COL = "driver_age"
LICENCE_YEARS_COL = "licence_years"
VEHICLE_AGE_COL = "vehicle_age"
RENEWAL_YEAR_COL = "renewal_year"
NEW_BUSINESS_COL = "new_business"
START_MONTH_COL = "start_month"

DROPPED_COLUMNS = {
    "N_claims_history": "contains the target: end-of-observation snapshot with N_claims_history >= N_claims_year",
    "R_Claims_history": "contains the target: derived from claims history",
    "Seniority": "end-of-observation snapshot, constant within ID",
    "Max_policies": "end-of-observation snapshot, constant within ID",
    "Max_products": "end-of-observation snapshot, constant within ID",
    "Lapse": "future information, used only for exposure",
    "Date_lapse": "future information, used only for exposure",
    "Premium": "output of the existing tariff, unknown before pricing",
    "Policies_in_force": "unclear whether it refers to the whole period, dropped conservatively",
}

KEEP_FOR_TARGET = [N_CLAIMS_COL, COST_CLAIMS_COL, EXPOSURE_COL]

# Rows outside the scope of the models. Type_risk 4 (agricultural vehicles) has
# 26 rows and no claims, so a GLM cannot estimate its own factor, and a merge
# with another level overprices it and changes that level (notebook 02). In
# practice it is a separate product. data.drop_out_of_scope removes these rows
# after the train/test split and folds are made, so the split stays the same.
OUT_OF_SCOPE_LEVELS = {"Type_risk": [4]}

# All features that notebook 02 tries. Backward selection with 5-fold CV on the
# train set keeps the GLM_BINNED_FEATURES and GLM_CATEGORICAL_FEATURES below.
GLM_CANDIDATE_BINNED_FEATURES = [
    DRIVER_AGE_COL,
    LICENCE_YEARS_COL,
    VEHICLE_AGE_COL,
    "Power",
    "Value_vehicle",
    "Weight",
]

GLM_CANDIDATE_CATEGORICAL_FEATURES = [
    "Type_risk",
    "Area",
    "Second_driver",
    "Type_fuel",
    "Distribution_channel",
    "Payment",
]

GLM_BINNED_FEATURES = [
    LICENCE_YEARS_COL,
    VEHICLE_AGE_COL,
    "Power",
    "Weight",
]

GLM_CATEGORICAL_FEATURES = [
    "Type_risk",
    "Area",
    "Second_driver",
    "Type_fuel",
    "Payment",
]

# Numeric features entered as one centered linear term (log scale).
GLM_LINEAR_FEATURES = [START_MONTH_COL]

GLM_EXCLUDED_FEATURES = {
    "Length": "strongly correlated with Weight and Cylinder_capacity, missing for about 10% of rows",
    RENEWAL_YEAR_COL: "only a diagnostic: start_month covers the time effect inside the window",
    NEW_BUSINESS_COL: "almost constant: 99.3% of the rows are new contracts",
}

# start_month is a control variable for late claim reports (IBNR): a later start
# leaves less time to report claims before the data was extracted. It is not a
# risk factor, so tariff relativities for it are not used.
CONTROL_FEATURES = [START_MONTH_COL]

N_BINS = 4
UNKNOWN_LEVEL = "unknown"
INTERCEPT_COL = "intercept"

XGB_NUMERIC_FEATURES = [
    DRIVER_AGE_COL,
    LICENCE_YEARS_COL,
    VEHICLE_AGE_COL,
    "Power",
    "Cylinder_capacity",
    "Value_vehicle",
    "N_doors",
    "Length",
    "Weight",
    "Area",
    "Second_driver",
    "Distribution_channel",
    "Payment",
    START_MONTH_COL,
]

XGB_CATEGORICAL_FEATURES = [
    "Type_risk",
    "Type_fuel",
]
# --- Deployment (train.py, predict.py, app/) ---------------------------------

# Setting and number of rounds chosen by 5-fold CV in notebook 05.
XGB_PARAMS = {
    "objective": "count:poisson",
    "tree_method": "hist",
    "eta": 0.05,
    "max_depth": 4,
    "min_child_weight": 1.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "seed": SEED,
}
XGB_N_ROUNDS = 186

GLM_ARTIFACT = ARTIFACTS_DIR / "glm.json"
XGB_ARTIFACT = ARTIFACTS_DIR / "xgb_model.json"
METADATA_ARTIFACT = ARTIFACTS_DIR / "metadata.json"
PARITY_ARTIFACT = ARTIFACTS_DIR / "parity_cases.json"

# The site predicts the claim frequency for one full policy year.
PREDICTION_EXPOSURE = 1.0
# start_month is a control for late claim reports. Month 0 (December 2017) had
# the longest time to report claims, so it is the most complete month.
PREDICTION_START_MONTH = 0

# Raw dataset columns that a policy needs (before the models pick their own).
POLICY_COLUMNS = [
    DRIVER_AGE_COL,
    LICENCE_YEARS_COL,
    VEHICLE_AGE_COL,
    "Power",
    "Weight",
    "Value_vehicle",
    "Cylinder_capacity",
    "N_doors",
    "Length",
    "Type_risk",
    "Area",
    "Second_driver",
    "Type_fuel",
    "Payment",
    "Distribution_channel",
]
POLICY_INT_COLUMNS = ["Type_risk", "Area", "Second_driver", "Payment", "Distribution_channel", "N_doors"]
POLICY_STR_COLUMNS = ["Type_fuel"]

# Codes from Segura-Gisbert, Lledo and Pavia (2024), the paper of the dataset.
CATEGORY_CODES = {
    "Type_risk": {"motorbike": 1, "van": 2, "passenger_car": 3},
    "Area": {"rural": 0, "urban": 1},
    "Second_driver": {"no": 0, "yes": 1},
    "Type_fuel": {"petrol": "P", "diesel": "D", "unknown": None},
    "Payment": {"annual": 0, "half_yearly": 1},
    "Distribution_channel": {"agent": 0, "broker": 1},
}

FEATURE_LABELS = {
    DRIVER_AGE_COL: "Driver age",
    LICENCE_YEARS_COL: "Licence years",
    VEHICLE_AGE_COL: "Vehicle age",
    "Power": "Power",
    "Weight": "Weight",
    "Value_vehicle": "Vehicle value",
    "Cylinder_capacity": "Cylinder capacity",
    "N_doors": "Doors",
    "Length": "Length",
    "Type_risk": "Vehicle type",
    "Area": "Area",
    "Second_driver": "Second driver",
    "Type_fuel": "Fuel",
    "Payment": "Payment",
    "Distribution_channel": "Channel",
    START_MONTH_COL: "Start month",
}
