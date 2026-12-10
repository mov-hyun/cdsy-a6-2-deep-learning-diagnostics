import numpy as np
import pytest

from diagnostics.baselines import (
    forecasts,
    lag_windows,
    load_rates,
    scores,
    target_indices,
)


def test_future_mutation_cannot_change_forecast():
    y = np.arange(1.0, 101.0)
    windows = lag_windows(y)
    # 70번째 인덱스부터 값을 바꿔도 그 날짜를 예측하는 창에는 변형된 값이 들어가지 않아야 한다.
    y[70:] += 800
    changed = lag_windows(y)
    for key, forecast in forecasts(windows).items():
        np.testing.assert_equal(forecast[:71], forecasts(changed)[key][:71])
    np.testing.assert_equal(windows[70], np.arange(51.0, 71.0))


def test_split_and_observation_count():
    dates, y = load_rates()
    splits = target_indices(len(y))
    assert dates[0].startswith("2018") and dates[-1].startswith("2024")
    assert len(y) > 7 * 200
    np.testing.assert_equal(
        np.concatenate(list(splits.values())), np.arange(20, len(y))
    )
    assert splits["Validation"][0] == len(y) * 7 // 10
    assert splits["Test"][0] == len(y) * 8 // 10


def test_scores():
    m = scores([2, 4], [3, 2])
    assert m == pytest.approx({"MAE": 1.5, "RMSE": np.sqrt(2.5), "MAPE": 50})
    with pytest.raises(ValueError):
        scores([0], [1])
