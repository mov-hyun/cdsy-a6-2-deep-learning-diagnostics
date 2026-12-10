"""축과 단위를 명시한 제출용 실험 그래프."""

from . import common  # noqa: F401  # pyplot보다 먼저 로컬 캐시와 백엔드를 설정한다.

# isort: split
from matplotlib import pyplot as plt


def loss_curves(history, models, path, unit):
    cols = 2
    fig, axes = plt.subplots(
        (len(models) + 1) // 2,
        cols,
        figsize=(10, 3.1 * ((len(models) + 1) // 2)),
        squeeze=False,
        constrained_layout=True,
    )
    # 모델마다 한 칸을 배정하고 같은 축에 Train과 Validation 손실을 그려 두 곡선의 격차를 보여 준다.
    for ax, name in zip(axes.flat, models):
        rows = [r for r in history if r["model"] == name]
        for split, color in (("Train", "#267080"), ("Validation", "#a54a34")):
            ax.plot(
                [r["epoch"] for r in rows],
                [r[split] for r in rows],
                label=split,
                color=color,
            )
        ax.set(title=name, xlabel="Epoch", ylabel=unit)
        ax.grid(alpha=0.2)
        ax.legend()
    for ax in list(axes.flat)[len(models) :]:
        ax.set_visible(False)
    fig.savefig(path, dpi=135)
    plt.close(fig)
