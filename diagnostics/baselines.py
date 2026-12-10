"""환율의 다음 관측일을 예측하는 베이스라인. python -m diagnostics.baselines"""

from datetime import date

import numpy as np

from .common import RESULTS, ROOT, read_csv, write_csv, write_json

DATA = ROOT / "data/DEXUSEU.csv"
OUT = RESULTS / "series"
WINDOW = 20


def load_rates(path=DATA):
    rows = read_csv(path)
    # 휴장일처럼 관측값이 없는 날짜는 건너뛴다. 따라서 예측 대상은 다음 관측일의 환율이다.
    valid = [r for r in rows if r["DEXUSEU"].strip() not in {"", ".", "NA"}]
    dates = np.array([r["observation_date"] for r in valid])
    values = np.array([float(r["DEXUSEU"]) for r in valid])
    if not all(date.fromisoformat(d) for d in dates) or not np.all(
        dates[1:] > dates[:-1]
    ):
        raise ValueError("날짜는 중복 없이 오름차순이어야 합니다.")
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError("환율은 유한한 양수여야 합니다.")
    return dates, values


def target_indices(n, window=WINDOW):
    # 분할 기준은 예측 대상일. Validation/Test 첫날도 이미 관측된 이전 구간을 참조한다.
    train_end, valid_end = n * 7 // 10, n * 8 // 10
    if not 0 < window < train_end < valid_end < n:
        raise ValueError("분할에 필요한 관측치가 부족합니다.")
    return {
        "Train": np.arange(window, train_end),
        "Validation": np.arange(train_end, valid_end),
        "Test": np.arange(valid_end, n),
    }


def lag_windows(values, window=WINDOW):
    # t번째 행의 마지막 입력은 t-1. 미래를 보지 않는 피처를 만든 뒤 대상일로 분할한다.
    out = np.full((len(values), window), np.nan)
    # values 전체의 창을 한 칸 앞당겨 쓰면 정답 t가 입력에 섞인다. 마지막 값은 명시적으로 제외한다.
    out[window:] = np.lib.stride_tricks.sliding_window_view(values[:-1], window)
    return out


def scores(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.size == 0 or np.any(actual == 0):
        raise ValueError("실제값과 예측값의 크기 또는 MAPE의 분모를 확인하세요.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("평가 구간의 결측값을 확인하세요.")
    # MAE는 평균 오차 크기, RMSE는 큰 오차에 민감한 지표다. MAPE는 실제 환율 대비 오차를 %로 나타낸다.
    error = predicted - actual
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error**2).mean())),
        "MAPE": float(100 * np.abs(error / actual).mean()),
    }


# 각 행의 마지막 값은 직전 환율이다. Naive는 그 값 하나를, SMA는 최근 5·10·20개 값의 평균을 쓴다.
def forecasts(windows):
    return {
        "Naive": windows[:, -1],
        **{f"SMA-{k}": windows[:, -k:].mean(axis=1) for k in (5, 10, 20)},
    }


def run():
    dates, values = load_rates()
    windows = lag_windows(values)
    splits = target_indices(len(values))
    metrics, predictions = [], []
    # 모든 모델에 같은 대상일 인덱스를 적용해 평가 기간 차이가 점수에 섞이지 않게 한다.
    for model, predicted in forecasts(windows).items():
        for split, idx in splits.items():
            metrics.append(
                dict(
                    model=model,
                    split=split,
                    n=len(idx),
                    **scores(values[idx], predicted[idx]),
                )
            )
            predictions.extend(
                {
                    "date": dates[t],
                    "split": split,
                    "model": model,
                    "actual": values[t],
                    "predicted": predicted[t],
                }
                for t in idx
            )
    write_csv(OUT / "baseline_metrics.csv", metrics)
    write_csv(OUT / "baseline_predictions.csv", predictions)
    write_json(
        OUT / "split.json",
        {
            key: {
                "first_target": dates[ix[0]],
                "last_target": dates[ix[-1]],
                "n_targets": len(ix),
            }
            for key, ix in splits.items()
        },
    )
    print(*(r for r in metrics if r["split"] == "Test"), sep="\n")


if __name__ == "__main__":
    run()
