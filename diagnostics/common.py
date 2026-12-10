"""두 트랙이 공통으로 쓰는 파일 및 그래프 설정."""

import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# 별도 환경 설정이 없으면 캐시를 저장소 안에 두고, 창을 열지 않는 백엔드로 그래프를 저장한다.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
os.environ.setdefault("MPLBACKEND", "Agg")


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        # 첫 레코드의 키 순서를 CSV 열 순서로 사용한다. 지표와 예측 내역이 같은 규칙으로 저장된다.
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        # CSV를 열 이름으로 접근할 수 있는 레코드 목록으로 읽는다. 숫자는 사용하는 쪽에서 변환한다.
        return list(csv.DictReader(file))


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n")
