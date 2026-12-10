"""같은 30장의 태그를 고정하고 epoch별 오답 수를 Validation 손실과 함께 기록한다."""

import json

from .common import RESULTS, read_csv, write_csv
from .plots import plt

EN = {
    "클래스 유사성": "Similar classes",
    "데이터 품질": "Image quality",
    "배경/잡음": "Background / occlusion",
    "라벨 오류 의심": "Possible label issue",
    "모델 한계": "Model limitation",
    "판단 유보": "Inconclusive",
}


def build(annotations, target, vision, origin):
    traces = read_csv(vision / "validation_epoch_predictions.csv")
    selection = json.loads((vision / "selection.json").read_text())
    selected = selection["selected"]
    selected_epoch = selection["best_epochs"][selected]
    history = {
        int(r["epoch"]): r
        for r in read_csv(vision / "history.csv")
        if r["model"] == selected
    }
    # 검토 태그는 이미지 ID에 고정한다. 각 epoch에서 변하는 것은 그 이미지에 대한 모델의 예측이다.
    ids = {r["image_id"]: r for r in annotations}
    if (
        len(ids) != len(annotations)
        or len(ids) < 30
        or any(r["review_status"] != origin for r in annotations)
    ):
        raise ValueError("고유한 30개 이상 사례와 일치하는 검토 출처가 필요합니다.")
    groups = {k: {i for i, r in ids.items() if r["tag"] == k} for k in EN}
    stats = []
    for epoch, h in sorted(history.items()):
        subset = [
            r for r in traces if r["model"] == selected and int(r["epoch"]) == epoch
        ]
        by_id = {r["image_id"]: r for r in subset}
        if len(by_id) != len(subset) or not ids.keys() <= by_id.keys():
            raise ValueError("epoch별 Validation 예측과 태그의 이미지 ID 불일치")
        # 선택 epoch의 예측이 검토 당시와 다르면 서로 다른 모델 실행에서 나온 자료일 수 있다.
        for i, r in ids.items():
            if (
                by_id[i]["actual"] != r["actual"]
                or selected != r["model"]
                or (epoch == selected_epoch and by_id[i]["predicted"] != r["predicted"])
            ):
                raise ValueError("태그 출처와 추적 실험 불일치")
        for tag, group in [*groups.items(), ("전체 Validation", set(by_id))]:
            if not group:
                continue  # 분모 0인 범주는 오류율을 정의할 수 없다.
            n = len(group)
            # 분모는 해당 그룹의 이미지 수다. 최종 오분류에서 고른 표본이므로 태그별 비율을 전체 오류율로 해석할 수 없다.
            errors = sum(by_id[i]["actual"] != by_id[i]["predicted"] for i in group)
            stats.append(
                {
                    "epoch": epoch,
                    "source": origin,
                    "tag": tag,
                    "n": n,
                    "errors": errors,
                    "error_pct": 100 * errors / n,
                    "train_loss": h["Train"],
                    "validation_loss": h["Validation"],
                }
            )
    write_csv(target / "tag_epoch_metrics.csv", stats)
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, constrained_layout=True
    )
    for tag in [*groups, "전체 Validation"]:
        part = [r for r in stats if r["tag"] == tag]
        if part:
            top.plot(
                [r["epoch"] for r in part],
                [r["error_pct"] for r in part],
                marker="o",
                linestyle="--" if tag == "전체 Validation" else "-",
                label=f"{EN.get(tag, 'All Validation')} (n={part[0]['n']})",
            )
    top.set(
        title=f"Fixed review cohort | {origin}",
        ylabel="Misclassified (%)",
        ylim=(-3, 105),
    )
    top.legend(fontsize=8, ncol=2)
    for split in ("Train", "Validation"):
        bottom.plot(
            list(history), [float(h[split]) for h in history.values()], label=split
        )
    bottom.set(xlabel="Epoch", ylabel="Cross-entropy")
    bottom.legend()
    fig.savefig(target / "tag_epoch.png", dpi=140)
    plt.close(fig)


def run():
    for folder, origin in (("ai_draft", "AI draft"), ("human", "human_confirmed")):
        target = RESULTS / "review" / folder
        if (target / "error_analysis.csv").is_file():
            build(
                read_csv(target / "error_analysis.csv"),
                target,
                RESULTS / "vision",
                origin,
            )


if __name__ == "__main__":
    run()
