import pandas as pd

from insurance_pricing import config, data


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


def test_drop_late_renewals_uses_cutoff():
    out = data.drop_late_renewals(data.keep_first_record(_rows()))
    assert (out[config.PERIOD_START_COL] < config.RENEWAL_CUTOFF).all()
    assert list(out[config.ID_COL]) == [1, 2]
