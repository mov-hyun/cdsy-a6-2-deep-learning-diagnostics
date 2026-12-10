import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from diagnostics.baselines import DATA, scores
from diagnostics.baselines import OUT as SERIES
from diagnostics.common import RESULTS, read_csv
from diagnostics.uncertainty import paired_gain

VISION = RESULTS / "vision"


def test_series_metrics_recompute_on_identical_test_dates():
    source = read_csv(SERIES / "baseline_predictions.csv") + read_csv(
        SERIES / "gru_predictions.csv"
    )
    metrics = [r for r in read_csv(SERIES / "metrics.csv") if r["split"] == "Test"]
    # 먼저 모든 모델의 평가일이 같은지 확인하고 날짜별 예측으로 저장된 지표를 다시 계산한다.
    check_dates = None
    for r in metrics:
        part = [p for p in source if p["model"] == r["model"] and p["split"] == "Test"]
        dates = [p["date"] for p in part]
        if check_dates is None:
            check_dates = dates
        assert check_dates == dates and len(dates) == len(set(dates)) == 350
        recomputed = scores(
            *[
                np.array([float(p[key]) for p in part])
                for key in ("actual", "predicted")
            ]
        )
        for k, v in recomputed.items():
            assert float(r[k]) == pytest.approx(v)
    assert (
        hashlib.sha256(DATA.read_bytes()).hexdigest()
        == "42d52cb45d7f5490e0a9ea095ecc65e69791ada576f37848defec53b29e9e2cb"
    )


def test_selected_checkpoints_and_vision_accuracy():
    metrics = read_csv(VISION / "metrics.csv")
    history = read_csv(VISION / "history.csv")
    preds = read_csv(VISION / "predictions.csv")
    selection = json.loads((VISION / "selection.json").read_text())
    assert (
        min(history, key=lambda h: float(h["Validation"]))["model"]
        == selection["selected"]
    )
    # 기록된 체크포인트가 해당 모델의 최저 Validation 손실 시점인지 확인한다.
    for row in metrics:
        model = row["model"]
        best = min(
            (h for h in history if h["model"] == model),
            key=lambda h: float(h["Validation"]),
        )
        assert int(row["epoch"]) == int(best["epoch"])
        subset = [
            p for p in preds if p["split"] == row["split"] and p["model"] == model
        ]
        assert len(subset) == len({p["image_id"] for p in subset}) == int(row["n"])
        assert sum(p["actual"] == p["predicted"] for p in subset) / len(
            subset
        ) == pytest.approx(float(row["accuracy"]))
        assert all(0 <= float(p["confidence"]) <= 1 for p in subset)


def test_uncertainty_preserves_pairing():
    assert paired_gain(np.ones(20), np.ones(20) * 0.5, draws=50) == pytest.approx(
        [50, 50]
    )


def test_figures_load_and_draft_is_distinct():
    for filename in (
        "series/loss.png",
        "series/prediction.png",
        "series/comparison.png",
        "vision/loss.png",
        "series/tuning.png",
        "review/gallery.png",
        "review/ai_draft/tag_gallery.png",
    ):
        with Image.open(RESULTS / filename) as figure:
            figure.verify()
    draft = read_csv(RESULTS / "review/ai_draft/error_analysis.csv")
    assert len(draft) == 30 and {r["review_status"] for r in draft} == {"AI draft"}
    assert (
        sum(int(r["n"]) for r in read_csv(RESULTS / "review/ai_draft/tag_counts.csv"))
        == 30
    )


def test_8shot_is_nested_and_validation_is_held_constant():
    main = read_csv(VISION / "split.csv")
    small = read_csv(VISION / "train_8shot.csv")
    assert len(small) == 40 and len({r["image_id"] for r in small}) == 40
    assert {r["image_id"] for r in small} <= {
        r["image_id"] for r in main if r["split"] == "Train"
    }
    assert {r["image_id"] for r in small}.isdisjoint(
        {r["image_id"] for r in main if r["split"] != "Train"}
    )
    for label in {r["label"] for r in small}:
        assert sum(r["label"] == label for r in small) == 8
