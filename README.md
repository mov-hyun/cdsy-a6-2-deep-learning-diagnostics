# Codyssey A6-2 · 딥러닝 성능 진단

옷 사진 32장씩으로 분류기를 학습하면 어느 옷을 가장 자주 혼동할까? 환율을 예측하는 GRU는 전날 환율을 그대로 쓰는 방법보다 정확할까? 두 질문에 대해 베이스라인을 먼저 측정하고, Validation에서 모델을 선택한 뒤 같은 Test 표본에서 개선량을 계산했다.

| 트랙 | Test에서 확인한 결과 | 리포트 |
|---|---|---|
| A · 의류 이미지 전이학습 | 5종 500장에서 직접 학습 64.8%, 분류기만 학습 67.4%, 전체 미세 조정 68.4%, 증강 후 전체 미세 조정 72.2%. Validation 손실 기준 대표 모델은 분류기만 학습한 ResNet-18이다. | [이미지 성능 진단](docs/VISION.md) · [오분류 사례와 검토](docs/ERROR_ANALYSIS.md) |
| B · 유로 환율 예측 | 350개 관측일에서 Naive MAE 0.003227, 기본 GRU 0.003405, 잔차 GRU 0.003219 USD/EUR. 잔차 GRU의 개선율은 0.23%였고 블록 재표집 95% 구간은 −0.29%~+0.74%였다. | [시계열 성능 진단과 누수 방지 근거](docs/SERIES.md) |

**제출 전 할 일**은 실제 오분류 30장에 대한 사람의 태깅이다. [검토 화면](results/review/review.html)을 내려받아 브라우저에서 열면 원본·정답·예측·신뢰도가 함께 나온다. [30건의 AI 관찰 초안](results/review/ai_draft/error_analysis.csv)은 사람의 검토 건수에 포함하지 않았다. 입력한 JSON으로 최종 표와 태그별 갤러리를 만드는 방법은 [검토 안내](docs/ERROR_ANALYSIS.md)에 있다.

## 과제 산출물

| 요구사항 | 확인 위치 |
|---|---|
| Few-shot CNN, 직접 학습과 전이학습, 동결 범위 실험 | [이미지 모델](diagnostics/vision.py) · [클래스당 8장과 32장 비교](results/vision/shot_budget.csv) · [분할 ID](results/vision/split.csv) |
| 실제 시계열 3년 이상, 7/1/2 시간순 분할 | [2018~2024년 환율](data/DEXUSEU.csv) · [출처와 단위](data/SOURCES.md) · [대상 날짜 경계](results/series/split.json) |
| 시계열 베이스라인 2종 이상과 RNN, MAE·RMSE·MAPE | [Naive와 SMA](diagnostics/baselines.py) · [GRU](diagnostics/series.py) · [모든 지표와 개선율](results/series/metrics.csv) |
| 편향·분산 진단과 개선 전략 | [이미지 진단](docs/VISION.md) · [시계열 진단](docs/SERIES.md) |
| 필수 시각화 4종 | [이미지 손실](results/vision/loss.png) · [시계열 손실](results/series/loss.png) · [예측과 실제](results/series/prediction.png) · [베이스라인 비교](results/series/comparison.png) · [오분류 갤러리](results/review/gallery.png) |
| 오분류 30건과 원인 태그 통계 | [개별 원본](results/review/images) · [AI 초안 통계](results/review/ai_draft/tag_counts.csv) · [태그별 갤러리 초안](results/review/ai_draft/tag_gallery.png). 사람의 최종 입력 대기 |
| 보너스 | [Attention 모델 결과](docs/SERIES.md) · [coarse-to-fine 탐색 결과](results/series/tuning.csv) · [탐색 시각화](results/series/tuning.png) |

## 실행 및 재현

Python 3.12와 CPU로 실행했다. 이 저장소에 들어 있는 보고서·이미지·CSV는 별도 학습 없이 열 수 있다. 아래 명령은 저장소 루트에서 실행한다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

동일한 macOS arm64 환경에서 실험에 사용한 버전까지 고정하려면 설치 파일로 [requirements-macos-arm64.lock](requirements-macos-arm64.lock)을 사용한다. 시드 136002를 고정했으나 다른 프레임워크 버전과 CPU에서는 수치가 조금 달라질 수 있다.

```bash
# 트랙 B. 베이스라인을 먼저 실행해 같은 예측일의 점수를 저장한다.
python -m diagnostics.baselines
python -m diagnostics.series
python -m diagnostics.uncertainty
python -m diagnostics.tuning

# 트랙 A. 원본·사전학습 가중치는 처음 한 번 내려받는다.
python -m diagnostics.vision
python -m diagnostics.shot_budget
python -m diagnostics.review
```

학습 결과는 `results/`에, 다시 쓸 모델 가중치는 Git에서 제외한 `checkpoints/`에 저장한다. 이미지 원본은 `data/raw/`, 사전학습 가중치는 `.cache/torch/`에 캐시한다. 시계열은 포함된 CSV만으로 재실행할 수 있다. 새 실험이 오분류 표본을 변경하면 기존 관찰 메모를 재사용하지 않고 이미지를 다시 검토한다.

[계획과 평가 기준](docs/PLAN.md) · [단계별 커밋](https://github.com/mov-hyun/cdsy-a6-2-deep-learning-diagnostics/commits/main/) · [자동 테스트](https://github.com/mov-hyun/cdsy-a6-2-deep-learning-diagnostics/actions)
