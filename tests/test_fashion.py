import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from diagnostics.fashion import LABELS, prepare, split_ids
from diagnostics.vision import training_mode


def test_stratified_splits_disjoint_and_reproducible():
    y = np.repeat(list(LABELS), 150)
    rows = split_ids(y, y)
    assert rows == split_ids(y, y)
    assert len({r["image_id"] for r in rows}) == len(rows)
    for label in LABELS.values():
        for split, n in [("Train", 32), ("Validation", 64), ("Test", 100)]:
            part = [r for r in rows if r["split"] == split and r["label"] == label]
            assert len(part) == n
            assert all((r["source"] == "t10k") == (split == "Test") for r in part)


def test_prepare_does_not_change_evaluation_inputs():
    x = torch.rand(4, 1, 64, 64)
    # 증강 전의 입력을 별도로 보관해 원본 텐서까지 바뀌는지 검사한다.
    start = x.clone()
    assert prepare(x).shape == (4, 3, 64, 64)
    torch.testing.assert_close(prepare(x), prepare(start))
    prepare(x, augment=True)
    torch.testing.assert_close(x, start)


def test_linear_probing_keeps_batchnorm_statistics_frozen():
    net = resnet18()
    training_mode(net, "Linear-probe")
    assert net.fc.training
    assert all(not m.training for m in net.modules() if isinstance(m, nn.BatchNorm2d))
    training_mode(net, "Full-tune")
    assert all(m.training for m in net.modules() if isinstance(m, nn.BatchNorm2d))
