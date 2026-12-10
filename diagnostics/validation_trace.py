"""원래 모델의 Validation 예측을 epoch마다 추적하고 8-shot 비교 예측을 확보한다."""

import json

import torch

from .common import read_csv, write_csv
from .fashion import NAMES, load_data
from .shot_budget import eight_shot
from .vision import OUT, fit


def collect(mode, data):
    rows = []

    # 매 epoch의 Validation 평가가 끝나면 각 이미지의 확률이 가장 높은 클래스를 기록한다.
    def record(epoch, items, probabilities):
        for r, pred in zip(items, probabilities.argmax(1).tolist(), strict=True):
            rows.append(
                {
                    "model": mode,
                    "epoch": epoch,
                    "image_id": r["image_id"],
                    "actual": r["label"],
                    "predicted": NAMES[pred],
                }
            )

    _, epoch, _ = fit(mode, data, on_validation=record)
    return rows, epoch


def run():
    torch.set_num_threads(4)
    data, _ = load_data()
    selected = json.loads((OUT / "selection.json").read_text())["selected"]
    rows, epoch = collect(selected, data)
    # 이전 제출의 모델과 실제로 같은지 검증한 뒤에만 학습 곡선과 연결한다.
    existing = {
        r["image_id"]: r["predicted"]
        for r in read_csv(OUT / "predictions.csv")
        if r["split"] == "Validation" and r["model"] == selected
    }
    if {r["image_id"]: r["predicted"] for r in rows if r["epoch"] == epoch} != existing:
        raise ValueError("재학습된 대표 모델의 Validation 예측이 기존 실험과 다릅니다.")
    write_csv(OUT / "validation_epoch_predictions.csv", rows)
    small = eight_shot(data)
    kept = []
    for mode in ("Scratch", "Linear-probe", "Full-tune"):
        rows, epoch = collect(mode, small)
        # 8장 실험의 예산 비교에는 Validation 손실로 선택된 epoch의 예측만 사용한다.
        kept.extend(r for r in rows if r["epoch"] == epoch)
    write_csv(OUT / "validation_8shot_predictions.csv", kept)


if __name__ == "__main__":
    run()
