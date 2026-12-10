"""과거 20개 관측값으로 다음 관측일의 환율을 예측한다."""

import copy
import json
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .baselines import (
    OUT,
    WINDOW,
    forecasts,
    lag_windows,
    load_rates,
    scores,
    target_indices,
)
from .common import ROOT, read_csv, write_csv, write_json
from .plots import loss_curves, plt

SEED = 136002
MODELS = ("GRU", "Residual-GRU", "Attention-Residual-GRU")


@dataclass(frozen=True)
class RateScaler:
    mean: float
    sd: float

    @classmethod
    def fit(cls, train):
        """오직 Train 원본 관측값으로 모표준편차(ddof=0)와 평균을 구한다."""
        mean, sd = float(train.mean()), float(train.std())
        if not np.isfinite(mean) or not np.isfinite(sd) or sd <= 0:
            raise ValueError("Train 평균/표준편차를 확인하세요.")
        return cls(mean, sd)

    # Train에서 구한 평균과 표준편차를 이후 날짜에도 그대로 적용한다.
    def transform(self, values):
        return (values - self.mean) / self.sd


def standardize(values, train_end):
    # Validation/Test에서 fit을 반복하면 미래 환율의 수준과 변동폭이 누출된다.
    scaler = RateScaler.fit(values[:train_end])
    return scaler.transform(values), scaler.mean, scaler.sd


class RateGRU(nn.Module):
    def __init__(self, mode, hidden=16):
        super().__init__()
        self.mode = mode
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.attention = nn.Linear(hidden, 1) if mode.startswith("Attention") else None
        self.head = nn.Linear(hidden, 1)
        if mode != "GRU":
            # 잔차 모델은 직전 환율에서 시작하며 보정할 변화량만 학습한다.
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        states, _ = self.gru(x)
        summary = states[:, -1]
        if self.attention is not None:
            # 시간축을 따라 가중치의 합을 1로 만들어 어느 관측일의 은닉 상태를 더 반영할지 학습한다.
            weights = self.attention(states).softmax(dim=1)
            summary = (states * weights).sum(dim=1)
        y = self.head(summary).squeeze(-1)
        # 기본 GRU의 출력은 환율 수준이다. 잔차 모델의 출력은 직전 환율에 더할 변화량이다.
        return y if self.mode == "GRU" else x[:, -1, 0] + y


def fit(
    name,
    x,
    y,
    splits,
    mean,
    sd,
    *,
    lr=0.002,
    hidden=16,
    epochs=25,
    save=True,
    model_builder=RateGRU,
):
    torch.manual_seed(SEED)
    model = model_builder(name, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    train = torch.as_tensor(splits["Train"])
    generator = torch.Generator().manual_seed(SEED)
    best, history = float("inf"), []
    for epoch in range(1, epochs + 1):
        model.train()
        # Train에 속한 창의 배치 순서만 섞는다. 각 창 안의 20개 관측값은 시간순으로 유지한다.
        for batch in train[torch.randperm(len(train), generator=generator)].split(64):
            optimizer.zero_grad()
            criterion(model(x[batch]), y[batch]).backward()
            # 순환층을 역전파하면서 기울기가 급격히 커질 때 한 번의 갱신 폭을 제한한다.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        row = {"model": name, "epoch": epoch}
        with torch.no_grad():
            for split in ("Train", "Validation"):
                idx = splits[split]
                error = model(x[idx]) - y[idx]
                row[split] = error.square().mean().item()
                if split == "Validation":
                    # 두 표준화 값의 차이에서는 평균이 상쇄된다. 표준편차만 곱하면 MAE가 원래 환율 단위로 돌아온다.
                    mae = error.abs().mean().item() * sd
        row["validation_MAE"] = mae
        history.append(row)
        # 다음 epoch에서 성능이 나빠져도 복원할 수 있도록 Validation MAE가 가장 작은 상태를 보관한다.
        if mae < best:
            best, state, best_epoch = mae, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(state)
    folder = ROOT / "checkpoints"
    folder.mkdir(exist_ok=True)
    if save:
        torch.save(
            {"state": state, "mode": name, "mean": mean, "sd": sd, "window": WINDOW},
            folder / f"{name}.pt",
        )
    return model.eval(), best_epoch, history


def run():
    # 먼저 저장한 베이스라인에서 비교 모델을 고른다. 모델 선택 단계에는 Test 점수를 쓰지 않는다.
    baseline_rows = read_csv(OUT / "baseline_metrics.csv")
    baseline_name = min(
        (r for r in baseline_rows if r["split"] == "Validation"),
        key=lambda r: float(r["MAE"]),
    )["model"]
    torch.set_num_threads(2)
    dates, rates = load_rates()
    splits = target_indices(len(rates))
    train_end = int(splits["Validation"][0])
    z, mean, sd = standardize(rates, train_end)
    x = torch.tensor(lag_windows(z), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(z, dtype=torch.float32)
    models, epochs, history = {}, {}, []
    for name in MODELS:
        model, epoch, curve = fit(name, x, y, splits, mean, sd)
        models[name], epochs[name] = model, epoch
        history.extend(curve)
    selected = min(
        MODELS,
        key=lambda name: min(
            r["validation_MAE"] for r in history if r["model"] == name
        ),
    )
    metrics, predictions = [], []
    benchmarks = forecasts(lag_windows(rates))
    for split, idx in splits.items():
        # 같은 구간의 베이스라인 오차로 나눈다. 개선율이 양수이면 해당 모델의 오차가 더 작다.
        refs = scores(rates[idx], benchmarks[baseline_name][idx])
        with torch.no_grad():
            # 신경망의 표준화된 예측을 USD/EUR로 되돌려 실측 환율·베이스라인과 직접 비교한다.
            outputs = {
                name: model(x[idx]).numpy().astype(float) * sd + mean
                for name, model in models.items()
            }
        outputs.update({name: p[idx] for name, p in benchmarks.items()})
        for name, pred in outputs.items():
            m = scores(rates[idx], pred)
            metrics.append(
                dict(
                    split=split,
                    model=name,
                    n=len(idx),
                    **m,
                    **{k + "_gain_pct": (1 - v / refs[k]) * 100 for k, v in m.items()},
                )
            )
            if name in models:
                predictions.extend(
                    {
                        "date": dates[t],
                        "split": split,
                        "model": name,
                        "actual": rates[t],
                        "predicted": v,
                    }
                    for t, v in zip(idx, pred)
                )
    write_json(
        OUT / "selection.json",
        {
            "seed": SEED,
            "train_mean": mean,
            "train_sd": sd,
            "baseline": baseline_name,
            "selected": selected,
            "epochs": epochs,
        },
    )
    write_csv(OUT / "metrics.csv", metrics)
    write_csv(OUT / "gru_predictions.csv", predictions)
    write_csv(OUT / "history.csv", history)
    loss_curves(history, MODELS, OUT / "loss.png", "Standardized MSE")
    test = [r for r in metrics if r["split"] == "Test"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        ax.barh(
            [r["model"] for r in test],
            [r[metric] for r in test],
            color=["#287181" if r["model"] == selected else "#8eafb2" for r in test],
        )
        ax.set(xlabel=f"{metric} (USD per EUR)", title="Test")
    fig.savefig(OUT / "comparison.png", dpi=140)
    plt.close(fig)
    rows = [r for r in predictions if r["split"] == "Test" and r["model"] == selected]
    fig, ax = plt.subplots(figsize=(10, 3.7), constrained_layout=True)
    days = np.array([r["date"] for r in rows], dtype="datetime64[D]")
    ax.plot(days, [r["actual"] for r in rows], color="#2271ae", label="Actual", lw=1.35)
    ax.plot(
        days,
        [r["predicted"] for r in rows],
        color="#bf4537",
        label=selected,
        lw=1.0,
        alpha=0.84,
    )
    ax.set(
        title="One-observation-ahead forecast on Test",
        ylabel="USD per EUR",
        xlabel="Target date",
    )
    ax.legend()
    fig.savefig(OUT / "prediction.png", dpi=140)
    plt.close(fig)
    print(
        json.dumps(
            {"selected": selected, "baseline": baseline_name, "test": test}, indent=2
        )
    )


if __name__ == "__main__":
    run()
