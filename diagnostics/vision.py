"""동일한 소량 데이터에서 직접 학습과 전이학습 범위를 비교한다."""

import copy

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .common import RESULTS, ROOT, write_csv, write_json
from .fashion import NAMES, SEED, load_data, prepare
from .plots import loss_curves

OUT = RESULTS / "vision"
MODES = ("Scratch", "Linear-probe", "Full-tune", "Full-tune-aug")
EPOCHS = 8


def make_model(mode):
    if mode not in MODES:
        raise ValueError(mode)
    weights = None if mode == "Scratch" else ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    if mode == "Linear-probe":
        model.requires_grad_(False)
    # 모든 실험에서 같은 분류기 초기값을 사용한다.
    torch.manual_seed(SEED)
    model.fc = nn.Linear(model.fc.in_features, len(NAMES))
    return model


def training_mode(model, mode):
    # 고정한 backbone의 BatchNorm 통계까지 보존해야 올바른 linear probing이다.
    if mode == "Linear-probe":
        model.eval()
        model.fc.train()
    else:
        model.train()


@torch.no_grad()
def evaluate(model, part):
    images, y, _ = part
    model.eval()
    logits = torch.cat([model(prepare(x)) for x in images.split(32)])
    loss = nn.functional.cross_entropy(logits, y).item()
    accuracy = (logits.argmax(1) == y).float().mean().item()
    return loss, accuracy, logits.softmax(1)


def fit(mode, data, *, on_validation=None):
    torch.manual_seed(SEED)
    net = make_model(mode)
    # 학습하는 범위 외 조건을 고정한다. 분류기 lr은 네 실험에서 동일하다.
    groups = [{"params": net.fc.parameters(), "lr": 0.001}]
    if mode != "Linear-probe":
        groups.append(
            {
                "params": [
                    p for k, p in net.named_parameters() if not k.startswith("fc.")
                ],
                "lr": 0.0003,
            }
        )
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    train_x, train_y, _ = data["Train"]
    rng = torch.Generator().manual_seed(SEED)
    history, best = [], float("inf")
    for epoch in range(1, EPOCHS + 1):
        training_mode(net, mode)
        for ix in torch.randperm(len(train_x), generator=rng).split(32):
            x = prepare(train_x[ix], augment=(mode == "Full-tune-aug"))
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(x), train_y[ix]).backward()
            optimizer.step()
        row = {"model": mode, "epoch": epoch}
        for split in ("Train", "Validation"):
            row[split], row[split + "_accuracy"], probabilities = evaluate(
                net, data[split]
            )
            if split == "Validation" and on_validation is not None:
                on_validation(epoch, data[split][2], probabilities)
        history.append(row)
        if row["Validation"] < best:
            best, best_epoch, state = (
                row["Validation"],
                epoch,
                copy.deepcopy(net.state_dict()),
            )
        print(mode, epoch, round(row["Validation"], 4), flush=True)
    return history, best_epoch, state


def run():
    torch.set_num_threads(4)
    data, rows = load_data()
    write_csv(OUT / "split.csv", rows)
    train_y = data["Train"][1]
    majority = int(torch.bincount(train_y).argmax())  # 동률이면 첫 클래스
    write_csv(
        OUT / "majority.csv",
        [
            {
                "split": s,
                "prediction": NAMES[majority],
                "accuracy": float((data[s][1] == majority).float().mean()),
            }
            for s in data
        ],
    )
    folder = ROOT / "checkpoints"
    folder.mkdir(exist_ok=True)
    histories, epochs = [], {}
    for mode in MODES:
        curve, epochs[mode], state = fit(mode, data)
        histories.extend(curve)
        torch.save(state, folder / f"{mode}.pt")
    selected = min(
        MODES, key=lambda m: min(r["Validation"] for r in histories if r["model"] == m)
    )
    metrics, predictions = [], []
    for mode in MODES:
        net = resnet18(num_classes=len(NAMES))
        net.load_state_dict(
            torch.load(folder / f"{mode}.pt", weights_only=True, map_location="cpu")
        )
        for split, part in data.items():
            loss, accuracy, probabilities = evaluate(net, part)
            metrics.append(
                {
                    "model": mode,
                    "split": split,
                    "epoch": epochs[mode],
                    "n": len(part[1]),
                    "loss": loss,
                    "accuracy": accuracy,
                }
            )
            for item, p in zip(part[2], probabilities):
                pred = NAMES[int(p.argmax())]
                predictions.append(
                    {
                        "model": mode,
                        "split": split,
                        "image_id": item["image_id"],
                        "actual": item["label"],
                        "predicted": pred,
                        "confidence": float(p.max()),
                    }
                )
    write_csv(OUT / "history.csv", histories)
    write_csv(OUT / "metrics.csv", metrics)
    write_csv(OUT / "predictions.csv", predictions)
    write_json(
        OUT / "selection.json",
        {
            "selected": selected,
            "best_epochs": epochs,
            "seed": SEED,
            "resnet18_weights": "ResNet18_Weights.IMAGENET1K_V1",
            "selection": "minimum Validation cross-entropy",
        },
    )
    loss_curves(histories, MODES, OUT / "loss.png", "Cross-entropy")
    print("Selected:", selected)


if __name__ == "__main__":
    run()
