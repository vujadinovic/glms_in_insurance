import numpy as np
import pandas as pd

from insurance_pricing import config, data, split


def _rows():
    return pd.DataFrame(
        {
            config.ID_COL: [2, 1, 1, 2, 3],
            config.PERIOD_START_COL: pd.to_datetime(
                ["2016-05-01", "2017-03-01", "2016-03-01", "2017-05-01", "2018-02-01"]
            ),
            config.N_CLAIMS_COL: [1, 2, 3, 0, 1],
        }
    )


def test_keep_first_record_takes_earliest_row_per_id():
    out = data.keep_first_record(_rows())
    assert list(out[config.ID_COL]) == [1, 2, 3]
    assert list(out[config.N_CLAIMS_COL]) == [3, 1, 1]
    assert out[config.ID_COL].is_unique


def test_select_period_keeps_window_only():
    rows = pd.DataFrame(
        {
            config.ID_COL: [1, 2, 3, 4],
            config.PERIOD_START_COL: pd.to_datetime(
                ["2017-11-30", "2017-12-01", "2018-06-30", "2018-07-01"]
            ),
        }
    )
    out = data.select_period(rows)
    assert list(out[config.ID_COL]) == [2, 3]


def _periods(start, next_renewal, lapse):
    return pd.DataFrame(
        {
            config.PERIOD_START_COL: pd.to_datetime(start),
            config.PERIOD_END_COL: pd.to_datetime(next_renewal),
            config.LAPSE_DATE_COL: pd.to_datetime(lapse),
        }
    )


def test_exposure_is_zero_when_lapse_on_or_before_start():
    df = _periods(
        ["2017-03-01", "2017-03-01"],
        ["2018-03-01", "2018-03-01"],
        ["2017-03-01", "2016-12-01"],
    )
    assert list(data.compute_exposure(df)) == [0.0, 0.0]


def test_exposure_ends_at_lapse_next_renewal_or_end_of_data():
    df = _periods(
        ["2017-01-01", "2017-01-01", "2018-06-01"],
        ["2018-01-01", "2018-01-01", "2019-06-01"],
        ["2017-07-02", None, None],
    )
    out = data.compute_exposure(df).to_numpy()
    expected = np.array([182, 365, (config.OBSERVATION_END - pd.Timestamp("2018-06-01")).days]) / 365
    assert np.allclose(out, expected)


def test_start_month_counts_from_window_start():
    rows = pd.DataFrame(
        {config.PERIOD_START_COL: pd.to_datetime(["2017-12-01", "2018-01-31", "2018-06-30"])}
    )
    assert list(data._months_between(config.PERIOD_START_MIN, rows[config.PERIOD_START_COL])) == [0, 1, 6]


def test_folds_keep_ids_together():
    df = pd.DataFrame({config.ID_COL: np.repeat(np.arange(50), 3)})
    out = split.assign_folds(df, n_folds=5)
    assert split.groups_are_disjoint(out, label_col=config.FOLD_COL)
    assert sorted(out[config.FOLD_COL].unique()) == [0, 1, 2, 3, 4]


def test_split_is_train_and_test_only():
    df = pd.DataFrame({config.ID_COL: np.arange(100)})
    out = split.assign_split(df)
    assert out[config.SPLIT_COL].value_counts().to_dict() == {"train": 80, "test": 20}


def test_single_year_claims_by_differencing():
    rows = pd.DataFrame(
        {
            config.ID_COL: [12, 12, 12, 7, 7, 9, 9],
            config.PERIOD_START_COL: pd.to_datetime(
                ["2016-04-05", "2017-04-05", "2018-04-05", "2016-01-01", "2017-01-01", "2016-01-01", "2017-01-01"]
            ),
            config.N_CLAIMS_COL: [8, 4, 0, 0, 2, 1, 1],
        }
    )
    out = data.add_single_year_claims(data.add_row_index(rows))
    by_id = out.groupby(config.ID_COL)[config.N_CLAIMS_COL].apply(list).to_dict()
    assert by_id[12] == [4, 4, 0]
    assert by_id[7] == [0, 2]
    assert by_id[9] == [1]  # first row has 0 < N(k) <= N(k+1), removed
    assert list(out.loc[out[config.ID_COL] == 12, config.ROW_INDEX_COL]) == [0, 1, 2]


def test_drop_out_of_scope_removes_listed_levels_only():
    df = pd.DataFrame({config.ID_COL: [1, 2, 3, 4], "Type_risk": [1, 4, 3, 4]})
    out = data.drop_out_of_scope(df, {"Type_risk": [4]})
    assert out[config.ID_COL].tolist() == [1, 3]
