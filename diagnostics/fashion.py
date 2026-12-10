"""Fashion-MNIST 원본 검증, 층화 표본 추출 및 3채널 전처리."""

import gzip
import hashlib
import struct
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

from .common import ROOT

SEED = 136002
LABELS = {0: "T-shirt", 2: "Pullover", 3: "Dress", 4: "Coat", 6: "Shirt"}
NAMES = tuple(LABELS.values())
BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


def read_idx(name):
    path = ROOT / "data/raw/fashion" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(BASE + name, timeout=90) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != FILES[name]:
            raise ValueError(f"다운로드한 원본 체크섬 불일치: {name}")
        path.write_bytes(content)
    # 캐시에 있는 파일도 해시를 확인해 일부만 내려받은 파일이나 다른 버전을 걸러낸다.
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != FILES[name]:
        raise ValueError(f"로컬 원본 체크섬 불일치: {path}")
    raw = gzip.decompress(content)
    # IDX 헤더의 첫 두 정수는 파일 종류와 표본 수다. 이미지 파일에만 높이와 너비가 뒤따른다.
    magic, n = struct.unpack(">II", raw[:8])
    if magic == 2051:
        h, w = struct.unpack(">II", raw[8:16])
        return np.frombuffer(raw[16:], np.uint8).reshape(n, h, w)
    if magic == 2049:
        return np.frombuffer(raw[8:], np.uint8).reshape(n)
    raise ValueError("지원하지 않는 IDX 형식")


def split_ids(train_labels, test_labels, seed=SEED, counts=(32, 64, 100)):
    rng = np.random.default_rng(seed)
    a, b, c = counts
    rows = []
    for class_id, name in LABELS.items():
        # 같은 클래스 안에서 원본 인덱스를 한 번 섞은 뒤 서로 겹치지 않는 두 구간을 Train과 Validation에 배정한다.
        source = rng.permutation(np.flatnonzero(train_labels == class_id))
        test = rng.permutation(np.flatnonzero(test_labels == class_id))
        if not 0 < a < 50 or len(source) < a + b or len(test) < c:
            raise ValueError("클래스별 원본 수와 few-shot 예산을 확인하세요.")
        for split, origin, indices in (
            ("Train", "train", source[:a]),
            ("Validation", "train", source[a : a + b]),
            ("Test", "t10k", test[:c]),
        ):
            rows.extend(
                {
                    "split": split,
                    "source": origin,
                    "index": int(i),
                    "image_id": f"{origin}-{i:05d}",
                    "class_id": class_id,
                    "label": name,
                }
                for i in indices
            )
    return rows


def load_data():
    arrays, labels = {}, {}
    for s in ("train", "t10k"):
        arrays[s] = read_idx(f"{s}-images-idx3-ubyte.gz")
        labels[s] = read_idx(f"{s}-labels-idx1-ubyte.gz")
    rows = split_ids(labels["train"], labels["t10k"])
    data = {}
    for split in ("Train", "Validation", "Test"):
        items = [r for r in rows if r["split"] == split]
        # 같은 순서로 픽셀, 정답, 원본 ID를 묶어 이후 오분류를 실제 이미지까지 추적할 수 있게 한다.
        raw = np.stack([arrays[r["source"]][r["index"]] for r in items])
        images = torch.from_numpy(raw).unsqueeze(1).float() / 255
        images = F.interpolate(
            images, size=(64, 64), mode="bilinear", align_corners=False
        )
        # 원본 라벨 번호가 불연속이므로 분류기의 다섯 출력에 맞춰 정답을 0~4로 다시 매긴다.
        targets = torch.tensor([NAMES.index(r["label"]) for r in items])
        data[split] = images, targets, items
    return data, rows


def prepare(x, augment=False):
    """load_data가 28×28 uint8을 /255 후 bilinear 64×64로 바꾼 입력을 받는다.

    N×1×64×64 float32를 RGB 순서로 복제한 후 채널별 (x−mean)/std를 적용한다.
    ImageNet mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225).
    결과는 N×3×64×64. 증강은 Train의 Full-tune-aug에만 사용한다.
    """
    if augment:
        # 좌우 방향과 2픽셀 이내의 위치 변화만 허용한다. 빈 영역은 원본 배경색 0을 쓴다.
        x = x.clone()
        flip = torch.rand(len(x)) < 0.5
        x[flip] = x[flip].flip(-1)
        padded = F.pad(x, (2, 2, 2, 2))
        shifts = torch.randint(5, (len(x), 2)).tolist()
        x = torch.stack(
            [img[:, a : a + 64, b : b + 64] for img, (a, b) in zip(padded, shifts)]
        )
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    sd = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x.expand(-1, 3, -1, -1) - mean) / sd
