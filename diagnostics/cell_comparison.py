"""같은 학습 루프에서 RNN, GRU, LSTM 셀만 바꿔 비교하는 후속 실험."""

import numpy as np
import torch
from torch import nn

from .baselines import OUT, lag_windows, load_rates, scores, target_indices
from .common import write_csv
from .plots import loss_curves
from .series import fit, standardize


class LevelRNN(nn.Module):
    def __init__(self, name, hidden):
        super().__init__()
        # 세 모델의 입력과 은닉 크기는 같게 두고, 과거 정보를 갱신하는 순환 셀만 바꾼다.
        cls = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[name]
        self.cell = cls(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        states, _ = self.cell(x)
        # 마지막 관측일의 은닉 상태를 다음 관측일의 환율 예측값 하나로 변환한다.
        return self.head(states[:, -1]).squeeze(-1)


def run():
    torch.set_num_threads(2)
    dates, y = load_rates()
    splits = target_indices(len(y))
    z, mean, sd = standardize(y, splits["Validation"][0])
    x = torch.tensor(lag_windows(z), dtype=torch.float32).unsqueeze(-1)
    target = torch.tensor(z, dtype=torch.float32)
    metrics, predictions, history = [], [], []
    names = ("RNN", "GRU", "LSTM")
    for name in names:
        model, epoch, curve = fit(
            name, x, target, splits, mean, sd, save=False, model_builder=LevelRNN
        )
        history.extend(curve)
        # 은닉 크기가 같아도 게이트 수에 따라 학습할 파라미터 수가 달라져 비교표에 함께 기록한다.
        params = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            for split, idx in splits.items():
                pred = model(x[idx]).numpy().astype(float) * sd + mean
                met = scores(y[idx], pred)
                naive = np.abs(y[idx] - y[idx - 1]).mean()
                metrics.append(
                    dict(
                        model=name,
                        split=split,
                        epoch=epoch,
                        parameters=params,
                        n=len(idx),
                        **met,
                        mae_gain_pct=100 * (1 - met["MAE"] / naive),
                    )
                )
                predictions.extend(
                    {
                        "model": name,
                        "split": split,
                        "date": dates[i],
                        "actual": y[i],
                        "predicted": p,
                    }
                    for i, p in zip(idx, pred, strict=True)
                )
    write_csv(OUT / "cell_metrics.csv", metrics)
    write_csv(OUT / "cell_predictions.csv", predictions)
    write_csv(OUT / "cell_history.csv", history)
    loss_curves(history, names, OUT / "cell_loss.png", "Standardized MSE")


if __name__ == "__main__":
    run()
