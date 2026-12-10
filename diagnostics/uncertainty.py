"""동일 Test 날짜의 절대 오차를 쌍으로 묶어 차이의 불확실성을 살펴본다."""

import json

import numpy as np

from .baselines import OUT
from .common import read_csv, write_json


def paired_gain(base, model, block=10, draws=5000, seed=136002):
    """연속 block개 관측일을 복원추출하는 circular block bootstrap."""
    base, model = np.asarray(base), np.asarray(model)
    n = len(base)
    if base.shape != model.shape or not 1 <= block <= n or base.mean() <= 0:
        raise ValueError("오차 배열, 블록 길이와 기준 오차를 확인하세요.")
    starts = np.random.default_rng(seed).integers(
        n, size=(draws, (n + block - 1) // block)
    )
    # 시작일마다 연속된 날짜 묶음을 뽑는다. 끝에 닿으면 처음으로 돌아가며 원래 평가일 수만큼 남긴다.
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    # 두 모델에 같은 날짜 묶음을 적용해야 쉬운 날과 어려운 날의 차이를 모델 효과와 혼동하지 않는다.
    gains = (1 - model[indices].mean(1) / base[indices].mean(1)) * 100
    return np.quantile(gains, [0.025, 0.975]).tolist()


def run():
    info = json.loads((OUT / "selection.json").read_text())

    def errors(path, name):
        return {
            r["date"]: abs(float(r["actual"]) - float(r["predicted"]))
            for r in read_csv(path)
            if r["model"] == name and r["split"] == "Test"
        }

    base = errors(OUT / "baseline_predictions.csv", info["baseline"])
    model = errors(OUT / "gru_predictions.csv", info["selected"])
    if base.keys() != model.keys():
        raise ValueError("평가일이 다릅니다.")
    dates = sorted(base)
    interval = paired_gain([base[d] for d in dates], [model[d] for d in dates])
    result = {
        "model": info["selected"],
        "baseline": info["baseline"],
        "block": 10,
        "draws": 5000,
        "seed": 136002,
        "metric": "MAE reduction (%)",
        "percentile_95": interval,
    }
    write_json(OUT / "uncertainty.json", result)
    print(result)


if __name__ == "__main__":
    run()
