import json

import numpy as np
import pytest
import torch

from diagnostics.common import RESULTS, read_csv
from diagnostics.fashion import prepare
from diagnostics.vision_metrics import classification, paired_effect


def test_normalization_exact_for_black_and_white_rgb():
    x = torch.tensor([0.0, 1.0])[:, None, None, None].expand(2, 1, 64, 64)
    out = prepare(x)
    means = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    torch.testing.assert_close(out[0, :, 8, 8], -means / std)
    torch.testing.assert_close(out[1, :, 8, 8], (1 - means) / std)


def test_paired_interval_uses_same_images_and_labels():
    rows = [
        {
            "image_id": str(i),
            "actual": "Shirt",
            "predicted": "Shirt" if i % 2 else "Coat",
        }
        for i in range(10)
    ]
    # 같은 예측의 행 순서만 뒤집는다. 위치가 아닌 이미지 ID로 짝지으면 정확도 차이는 0이다.
    assert paired_effect(rows, rows[::-1], 32)["upper_95_pp"] == 0
    with pytest.raises(ValueError):
        paired_effect(rows, rows[:-1], 32)
    changed = [dict(r) for r in rows]
    changed[3]["actual"] = "Dress"
    with pytest.raises(ValueError):
        paired_effect(rows, changed, 32)


def test_f1_and_budget_comparison():
    rows = read_csv(RESULTS / "vision/predictions.csv")
    subset = [
        r for r in rows if r["split"] == "Validation" and r["model"] == "Linear-probe"
    ]
    cls, summary = classification(subset)
    assert next(r["recall"] for r in cls if r["label"] == "Shirt") == 17 / 64
    assert summary["macro_F1"] == pytest.approx(np.mean([r["F1"] for r in cls]))
    scores = read_csv(RESULTS / "vision/shot_budget_intervals.csv")
    assert len(scores) == 7 and all(int(r["n"]) == 320 for r in scores)
    for r in scores:
        assert float(r["gain_pp"]) == pytest.approx(
            100 * (float(r["new_accuracy"]) - float(r["base_accuracy"]))
        )


def test_epoch_tag_rates_match_individual_predictions_and_loss():
    v = RESULTS / "vision"
    d = RESULTS / "review/ai_draft"
    tags = {r["image_id"]: r["tag"] for r in read_csv(d / "error_analysis.csv")}
    trace = read_csv(v / "validation_epoch_predictions.csv")
    selected = json.loads((v / "selection.json").read_text())["selected"]
    history = {
        r["epoch"]: r for r in read_csv(v / "history.csv") if r["model"] == selected
    }
    stats = read_csv(d / "tag_epoch_metrics.csv")
    for s in stats:
        subset = [
            r
            for r in trace
            if r["epoch"] == s["epoch"]
            and (s["tag"] == "전체 Validation" or tags.get(r["image_id"]) == s["tag"])
        ]
        assert len(subset) == len({r["image_id"] for r in subset}) == int(s["n"])
        assert sum(r["actual"] != r["predicted"] for r in subset) == int(s["errors"])
        assert 100 * int(s["errors"]) / len(subset) == pytest.approx(
            float(s["error_pct"])
        )
        assert float(s["validation_loss"]) == float(history[s["epoch"]]["Validation"])
        assert s["source"] == "AI draft"
    assert {r["epoch"] for r in stats} == set(history)
