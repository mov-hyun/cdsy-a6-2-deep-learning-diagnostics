import numpy as np
import pytest

from diagnostics.baselines import OUT, load_rates, scores
from diagnostics.common import read_csv
from diagnostics.series import RateScaler
from diagnostics.series_regimes import classify


def test_regime_is_known_before_the_forecast_and_cutoffs_are_frozen():
    _, rates = load_rates()
    train_end = len(rates) * 7 // 10
    t = len(rates) - 50
    vol, cuts, bins = classify(rates, train_end)
    changed = rates.copy()
    # 대상일 이후의 환율을 바꿔도 그날 예측에 사용할 변동성 구간은 그대로여야 한다.
    changed[t:] *= 1.9
    v2, c2, b2 = classify(changed, train_end)
    np.testing.assert_equal(cuts, c2)
    np.testing.assert_equal(vol[: t + 1], v2[: t + 1])
    np.testing.assert_equal(bins[: t + 1], b2[: t + 1])
    np.testing.assert_allclose(vol[t], 100 * np.diff(np.log(rates[t - 21 : t])).std())


def test_cell_comparison_uses_same_test_dates_and_reproduces_original_gru():
    dates, rates = load_rates()
    pred = read_csv(OUT / "cell_predictions.csv")
    metrics = read_csv(OUT / "cell_metrics.csv")
    for r in metrics:
        subset = [
            p for p in pred if (p["split"], p["model"]) == (r["split"], r["model"])
        ]
        a, b = (
            np.array([float(p[k]) for p in subset]) for k in ["actual", "predicted"]
        )
        if r["split"] == "Test":
            assert [p["date"] for p in subset] == list(dates[len(rates) * 8 // 10 :])
        for k, v in scores(a, b).items():
            assert float(r[k]) == pytest.approx(v)
    old = read_csv(OUT / "metrics.csv")
    for split in ("Validation", "Test"):

        def gru(rows, split=split):
            return next(
                float(r["MAE"])
                for r in rows
                if r["split"] == split and r["model"] == "GRU"
            )

        assert gru(old) == pytest.approx(gru(metrics), abs=1e-10)


def test_regime_aggregates_reproduce_test_mae():
    rows = read_csv(OUT / "regime_metrics.csv")
    expected = next(
        float(r["MAE"])
        for r in read_csv(OUT / "metrics.csv")
        if r["split"] == "Test" and r["model"] == "Residual-GRU"
    )
    for group in ["volatility", "quarter"]:
        subset = [r for r in rows if r["group"] == group]
        assert sum(int(r["n"]) for r in subset) == 350
        assert sum(
            int(r["n"]) * float(r["model_MAE"]) for r in subset
        ) / 350 == pytest.approx(expected)


def test_scaler_transform_is_fixed():
    scaler = RateScaler.fit(np.array([1.0, 3.0]))
    np.testing.assert_equal(scaler.transform(np.array([2.0, 4.0])), [0.0, 2.0])
    with pytest.raises(ValueError):
        RateScaler.fit(np.ones(3))


def test_regime_uncertainty_keeps_date_pairs_and_uses_all_test_dates():
    from diagnostics.series_regimes import volatility_intervals

    rows = read_csv(OUT / "regime_daily.csv")
    saved = read_csv(OUT / "regime_intervals.csv")
    assert sum(int(r["n"]) for r in saved) == len(rows) == 350
    original = {
        r["bucket"]: float(r["mae_gain_pct"])
        for r in read_csv(OUT / "regime_metrics.csv")
        if r["group"] == "volatility"
    }
    for r in saved:
        assert float(r["gain_pct"]) == pytest.approx(original[r["regime"]])
        assert int(r["valid_draws"]) == 5000
    # 두 예측이 매일 같으면 어떤 날짜 블록을 뽑더라도 개선율과 표준오차가 모두 0이다.
    same = [dict(r, forecast=r["naive"]) for r in rows]
    for r in volatility_intervals(same, draws=100):
        assert (r["se_pct_points"], r["low_95_pct"], r["high_95_pct"]) == (0, 0, 0)
