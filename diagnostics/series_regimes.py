"""예측 직전의 변동성으로 정한 구간과 달력 분기별 Test 오차 비교."""

import json
from itertools import groupby

import numpy as np

from .baselines import OUT, lag_windows, load_rates, target_indices
from .common import read_csv, write_csv, write_json
from .plots import plt


def classify(rates, train_end):
    # t의 특성은 t-20..t-1일에 끝난 로그 변화율의 표준편차(%)다.
    # 당일 환율은 정답을 채점할 때만 본다.
    changes = np.r_[np.nan, 100 * np.diff(np.log(rates))]
    volatility = lag_windows(changes).std(axis=1)
    # 변화율 20개에 필요한 관측값은 21개다. 이력이 충분한 Train 날짜에서만 낮음·중간·높음의 경계를 정한다.
    cuts = np.quantile(volatility[21:train_end], [1 / 3, 2 / 3])
    return volatility, cuts, np.searchsorted(cuts, volatility, side="right")


def summarize(label, pairs, group):
    v = lambda key: np.array([float(r[key]) for r in pairs])
    actual = v("actual")
    base, model = (np.abs(v(k) - actual).mean() for k in ("naive", "forecast"))
    return {
        "group": group,
        "bucket": label,
        "first": pairs[0]["date"],
        "last": pairs[-1]["date"],
        "n": len(pairs),
        "past_vol_pct": v("past_vol_pct").mean(),
        "mean_abs_move_pct": v("abs_move_pct").mean(),
        "naive_MAE": base,
        "model_MAE": model,
        "mae_gain_pct": 100 * (1 - model / base),
    }


def volatility_intervals(daily, *, block=10, draws=5000, seed=136002):
    """날짜 블록 전체를 함께 뽑은 뒤 각 반복 안에서 변동성별 MAE 차이를 계산한다."""
    n = len(daily)
    if not 1 <= block <= n or draws < 2:
        raise ValueError("관측일 수, 블록 길이와 반복 수를 확인하세요.")
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(draws, (n + block - 1) // block))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    actual = np.array([float(r["actual"]) for r in daily])
    a, b = [
        np.abs(np.array([float(r[k]) for r in daily]) - actual)
        for k in ("naive", "forecast")
    ]
    regimes = np.array([r["regime"] for r in daily])
    out = []
    for name in ("Low", "Middle", "High"):
        member = regimes == name
        # 연속된 날짜 블록을 먼저 뽑고 그 안에서 해당 구간의 날짜만 골라 두 모델의 오차를 짝지어 비교한다.
        mask = member[idx]
        den = (mask * a[idx]).sum(axis=1)
        keep = den > 0
        if not member.any() or keep.sum() < 2 or a[member].sum() <= 0:
            raise ValueError("변동성 구간의 유효 표본이 부족합니다.")
        # 두 모델의 평가일 수가 같으므로 절대오차 합의 비율은 MAE의 비율과 같다.
        gains = 100 * (1 - (mask * b[idx]).sum(axis=1)[keep] / den[keep])
        lo, hi = np.quantile(gains, [0.025, 0.975])
        out.append(
            {
                "regime": name,
                "n": int(member.sum()),
                "gain_pct": 100 * (1 - b[member].sum() / a[member].sum()),
                "se_pct_points": gains.std(ddof=1),
                "low_95_pct": lo,
                "high_95_pct": hi,
                "block_days": block,
                "valid_draws": int(keep.sum()),
                "seed": seed,
            }
        )
    return out


def run():
    dates, y = load_rates()
    splits = target_indices(len(y))
    vol, cuts, regime = classify(y, splits["Validation"][0])
    model = json.loads((OUT / "selection.json").read_text())["selected"]
    pred = {
        r["date"]: r
        for r in read_csv(OUT / "gru_predictions.csv")
        if r["model"] == model and r["split"] == "Test"
    }
    daily = []
    names = ("Low", "Middle", "High")
    for i in splits["Test"]:
        # 배열 위치 대신 날짜를 키로 연결해 각 예측을 실제로 평가한 날의 환율과 비교한다.
        row = pred[dates[i]]
        if float(row["actual"]) != y[i]:
            raise ValueError("환율 날짜와 예측값의 정답 불일치")
        quarter = f"{dates[i][:4]}-Q{1 + (int(dates[i][5:7]) - 1) // 3}"
        daily.append(
            {
                "date": dates[i],
                "quarter": quarter,
                "regime": names[regime[i]],
                "past_vol_pct": vol[i],
                "abs_move_pct": 100 * abs(y[i] / y[i - 1] - 1),
                "actual": y[i],
                "naive": y[i - 1],
                "forecast": row["predicted"],
            }
        )
    summaries = [
        summarize(name, [r for r in daily if r["regime"] == name], "volatility")
        for name in names
    ]
    summaries.extend(
        summarize(q, list(rows), "quarter")
        for q, rows in groupby(daily, lambda r: r["quarter"])
    )
    write_csv(OUT / "regime_intervals.csv", volatility_intervals(daily))
    write_csv(OUT / "regime_daily.csv", daily)
    write_csv(OUT / "regime_metrics.csv", summaries)
    write_json(
        OUT / "regime_definition.json",
        {
            "model": model,
            "past_observed_returns": 20,
            "train_tertiles_pct": cuts.tolist(),
        },
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, group in zip(axes, ("volatility", "quarter"), strict=True):
        part = [r for r in summaries if r["group"] == group]
        x = np.arange(len(part))
        for shift, col, label, color in [
            (-0.18, "naive_MAE", "Naive", "#999999"),
            (0.18, "model_MAE", model, "#287181"),
        ]:
            ax.bar(
                x + shift, [r[col] for r in part], width=0.36, label=label, color=color
            )
        ax.set(
            xticks=x,
            xticklabels=[r["bucket"] for r in part],
            ylabel="Test MAE (USD per EUR)",
            title="Prior volatility (Train cutoffs)"
            if group == "volatility"
            else "Calendar quarter",
        )
        ax.tick_params(axis="x", rotation=35)
        ax.legend()
    fig.savefig(OUT / "regime_mae.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    run()
