"""보너스 실험. 사전에 정한 기본 비교를 유지하고 Validation만으로 근방을 탐색한다."""

import numpy as np
import torch

from .baselines import OUT, lag_windows, load_rates, target_indices
from .common import write_csv, write_json
from .plots import plt
from .series import fit, standardize


def run():
    torch.set_num_threads(2)
    _, rates = load_rates()
    splits = target_indices(len(rates))
    # 탐색 과정에서 Test 값 자체가 보이지 않도록 물리적으로 자른다.
    train_end, test_start = splits["Validation"][0], splits["Test"][0]
    z, mean, sd = standardize(rates[:test_start], train_end)
    x = torch.tensor(lag_windows(z), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(z, dtype=torch.float32)
    rows = []

    def trial(stage, lr, hidden):
        _, epoch, curve = fit(
            "Residual-GRU",
            x,
            y,
            splits,
            mean,
            sd,
            lr=lr,
            hidden=hidden,
            epochs=12,
            save=False,
        )
        rows.append(
            {
                "stage": stage,
                "lr": lr,
                "hidden": hidden,
                "best_epoch": epoch,
                "validation_MAE": min(r["validation_MAE"] for r in curve),
            }
        )

    # 먼저 넓게 떨어진 학습률 세 개를 두 은닉 크기에서 비교한다.
    for hidden in (8, 24):
        for lr in (0.0002, 0.002, 0.02):
            trial("coarse", lr, hidden)
    coarse = rows.copy()
    best = min(coarse, key=lambda r: r["validation_MAE"])
    # 첫 단계에서 고른 은닉 크기를 고정하고 가장 좋았던 학습률의 주변만 더 살펴본다.
    for multiplier in (0.5, 2.0):
        trial("fine", best["lr"] * multiplier, best["hidden"])
    winner = min(rows, key=lambda r: r["validation_MAE"])
    # 같은 조건에 대한 주변 평균의 범위를 비교한다. 탐색 범위와 단일 시드 안에서만 해석한다.
    effects = {}
    for key in ("lr", "hidden"):
        means = [
            np.mean([r["validation_MAE"] for r in coarse if r[key] == v])
            for v in {r[key] for r in coarse}
        ]
        effects[key] = float(max(means) - min(means))
    write_csv(OUT / "tuning.csv", rows)
    write_json(
        OUT / "tuning.json", {"winner": winner, "coarse_marginal_range": effects}
    )
    fig, ax = plt.subplots(figsize=(7, 3.7), constrained_layout=True)
    for width in (8, 24):
        points = [r for r in coarse if r["hidden"] == width]
        ax.plot(
            [r["lr"] for r in points],
            [r["validation_MAE"] for r in points],
            marker="o",
            label=f"Coarse, hidden={width}",
        )
    points = rows[len(coarse) :]
    ax.scatter(
        [r["lr"] for r in points],
        [r["validation_MAE"] for r in points],
        marker="*",
        s=95,
        color="#b05a39",
        label=f"Fine, hidden={best['hidden']}",
    )
    ax.set(
        xscale="log",
        xlabel="Learning rate (log scale)",
        ylabel="Validation MAE (USD per EUR)",
    )
    ax.legend()
    fig.savefig(OUT / "tuning.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    run()
