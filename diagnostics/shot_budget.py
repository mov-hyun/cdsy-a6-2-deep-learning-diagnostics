"""같은 Validation을 유지하고 클래스당 Train 예산만 줄이는 추가 실험."""

import torch

from .common import read_csv, write_csv
from .fashion import NAMES, load_data
from .plots import loss_curves
from .vision import OUT, fit


def eight_shot(data):
    x, y, items = data["Train"]
    # 32장 실험과 중첩되는 부분집합. Validation 표본은 새로 추출하지 않는다.
    ids = torch.cat([torch.where(y == c)[0][:8] for c in range(len(NAMES))])
    return {
        "Train": (x[ids], y[ids], [items[i] for i in ids]),
        "Validation": data["Validation"],
    }


def run():
    torch.set_num_threads(4)
    data, _ = load_data()
    small = eight_shot(data)
    write_csv(OUT / "train_8shot.csv", small["Train"][2])
    rows, history = [], []
    main = read_csv(OUT / "history.csv")
    for mode in ("Linear-probe", "Full-tune"):
        curve, epoch, _ = fit(mode, small)
        history.extend(curve)
        # 8장·32장 실험에서 각각 Validation 손실이 가장 낮은 epoch를 골라 같은 표에 기록한다.
        for n, best in [
            (8, curve[epoch - 1]),
            (
                32,
                min(
                    (r for r in main if r["model"] == mode),
                    key=lambda r: float(r["Validation"]),
                ),
            ),
        ]:
            rows.append(
                {
                    "shots": n,
                    "model": mode,
                    "epoch": best["epoch"],
                    "train_loss": best["Train"],
                    "validation_loss": best["Validation"],
                    "validation_accuracy": best["Validation_accuracy"],
                }
            )
    write_csv(OUT / "shot_budget.csv", rows)
    write_csv(OUT / "history_8shot.csv", history)
    loss_curves(
        history, ("Linear-probe", "Full-tune"), OUT / "loss_8shot.png", "Cross-entropy"
    )


if __name__ == "__main__":
    run()
