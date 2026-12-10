"""분할별 F1과 동일 Validation 이미지에 대한 paired bootstrap 비교."""

import json

import numpy as np

from .common import read_csv, write_csv
from .fashion import NAMES, SEED
from .vision import MODES, OUT


def classification(rows):
    # 혼동행렬의 행은 실제 클래스, 열은 예측 클래스다. 대각선은 맞힌 수다.
    matrix = np.zeros((len(NAMES), len(NAMES)), dtype=int)
    for r in rows:
        matrix[NAMES.index(r["actual"]), NAMES.index(r["predicted"])] += 1

    def safe(a, b):
        return a / b if b else 0.0

    classes = []
    for i, label in enumerate(NAMES):
        hit = matrix[i, i]
        # 정밀도의 분모는 해당 클래스로 예측한 수, 재현율의 분모는 실제로 그 클래스인 수다.
        precision = safe(hit, matrix[:, i].sum())
        recall = safe(hit, matrix[i].sum())
        classes.append(
            {
                "label": label,
                "n": int(matrix[i].sum()),
                "precision": precision,
                "recall": recall,
                "F1": safe(2 * precision * recall, precision + recall),
            }
        )
    return classes, {
        "accuracy": matrix.trace() / matrix.sum(),
        "macro_F1": np.mean([r["F1"] for r in classes]),
    }


def paired_effect(a, b, draws=5000):
    def keyed(rows):
        d = {r["image_id"]: r for r in rows}
        if len(d) != len(rows):
            raise ValueError("이미지 ID 중복")
        return d

    left, right = keyed(a), keyed(b)
    if left.keys() != right.keys() or any(
        r["actual"] != right[i]["actual"] for i, r in left.items()
    ):
        raise ValueError("동일한 이미지와 정답에서만 비교할 수 있습니다.")
    keys = sorted(left)
    labels = np.array([left[i]["actual"] for i in keys])

    def correct(src):
        return np.array([int(src[i]["actual"] == src[i]["predicted"]) for i in keys])

    base, new = correct(left), correct(right)
    rng = np.random.default_rng(SEED)
    # 동일한 이미지 쌍을 함께 추출하고 클래스별 원래 평가 비중을 보존한다.
    groups = [np.flatnonzero(labels == name) for name in sorted(set(labels))]
    sampled = np.concatenate(
        [rng.choice(g, size=(draws, len(g)), replace=True) for g in groups], axis=1
    )
    # 같은 이미지에서 두 모델의 정답 여부를 뺀다. 평균에 100을 곱한 값은 정확도 차이(%p)다.
    diffs = (new - base)[sampled].mean(axis=1) * 100
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "n": len(keys),
        "base_accuracy": base.mean(),
        "new_accuracy": new.mean(),
        "gain_pp": 100 * (new - base).mean(),
        "relative_accuracy_gain_pct": 100 * (new.mean() / base.mean() - 1)
        if base.mean()
        else None,
        "lower_95_pp": lo,
        "upper_95_pp": hi,
    }


def run():
    rows = read_csv(OUT / "predictions.csv")
    selected = json.loads((OUT / "selection.json").read_text())["selected"]
    # 검토 순서만 정한다. 고신뢰 오답이라고 원본 라벨을 자동으로 바꾸지 않는다.
    queue = sorted(
        (
            r
            for r in rows
            if r["model"] == selected
            and r["split"] == "Validation"
            and r["actual"] != r["predicted"]
            and float(r["confidence"]) >= 0.8
        ),
        key=lambda r: -float(r["confidence"]),
    )
    queue_path = OUT / "high_confidence_errors.csv"
    if queue:
        write_csv(queue_path, queue)
    else:
        queue_path.write_text("model,split,image_id,actual,predicted,confidence\n")
    classes, means = [], []
    for mode in MODES:
        for split in ("Validation", "Test"):
            labs, avg = classification(
                [r for r in rows if r["model"] == mode and r["split"] == split]
            )
            classes.extend(dict(model=mode, split=split, **r) for r in labs)
            means.append(dict(model=mode, split=split, **avg))
    write_csv(OUT / "per_class.csv", classes)
    write_csv(OUT / "macro_metrics.csv", means)
    small = read_csv(OUT / "validation_8shot_predictions.csv")
    sets = {
        (n, mode): [r for r in pred if r["model"] == mode]
        for n, pred in [
            (8, small),
            (32, [r for r in rows if r["split"] == "Validation"]),
        ]
        for mode in ("Scratch", "Linear-probe", "Full-tune")
    }
    # 같은 장수에서 전이학습 효과를 먼저 비교한 뒤, 같은 모델에서 장수를 늘린 효과를 따로 계산한다.
    comparisons = [
        ((n, "Scratch"), (n, m)) for n in [8, 32] for m in ["Linear-probe", "Full-tune"]
    ]
    comparisons += [((8, m), (32, m)) for m in ("Scratch", "Linear-probe", "Full-tune")]
    gains = []
    for (n, a), (k, b) in comparisons:
        gains.append(
            dict(
                base_shots=n,
                base_model=a,
                new_shots=k,
                new_model=b,
                split="Validation",
                **paired_effect(sets[n, a], sets[k, b]),
            )
        )
    write_csv(OUT / "shot_budget_intervals.csv", gains)


if __name__ == "__main__":
    run()
