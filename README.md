# Codyssey A6-2 · 딥러닝 성능 진단

옷 사진 32장씩으로 분류기를 학습하면 어느 옷을 가장 자주 혼동할까? 환율을 예측하는 GRU는 전날 환율을 그대로 쓰는 방법보다 정확할까? 두 질문에 대해 베이스라인을 먼저 측정하고, Validation에서 모델을 선택한 뒤 같은 Test 표본에서 개선량을 계산했다.

| 트랙 | Test에서 확인한 결과 | 리포트 |
|---|---|---|
| A · 의류 이미지 전이학습 | 5종 500장에서 직접 학습 64.8%, 분류기만 학습 67.4%, 전체 미세 조정 68.4%, 증강 후 전체 미세 조정 72.2%. Validation 손실 기준 대표 모델은 분류기만 학습한 ResNet-18이다. | [이미지 성능 진단](docs/VISION.md) · [오분류 사례와 검토](docs/ERROR_ANALYSIS.md) |
| B · 유로 환율 예측 | 350개 관측일에서 Naive MAE 0.003227, 기본 GRU 0.003405, 잔차 GRU 0.003219 USD/EUR. 잔차 GRU의 개선율은 0.23%였고 블록 재표집 95% 구간은 −0.29%~+0.74%였다. | [시계열 성능 진단과 누수 방지 근거](docs/SERIES.md) |

**제출 전 할 일**은 실제 오분류 30장에 대한 사람의 태깅이다. [검토 화면](results/review/review.html)을 내려받아 브라우저에서 열면 원본·정답·예측·신뢰도가 함께 나온다. 각 사진에서 **내가 관찰한 내용**을 선택하거나 직접 작성한 뒤, 맨 아래에서 검토 결과 JSON을 내려받는다. [30건의 AI 관찰 초안](results/review/ai_draft/error_analysis.csv)은 사람의 검토 건수에 포함하지 않았다. 입력한 JSON으로 최종 표와 태그별 갤러리를 만드는 방법은 [검토 안내](docs/ERROR_ANALYSIS.md)에 있다.

이미지 대표 모델은 **Validation 교차 엔트로피**, 환율 대표 모델은 **Validation MAE**가 가장 낮은 체크포인트로 정했다. 7/1/2 시간순 분할·윈도우 경계는 [단위 테스트](tests/test_baselines.py), Train에서 fit한 평균과 표준편차는 [실행 결과](results/series/selection.json)에서 확인할 수 있다.

## 사전평가에서 지적된 항목

| 평가 항목 | 확인할 수 있는 근거 |
|---|---|
| #4 · 사람이 직접 태깅한 30건 | **미완료.** 위 검토 화면에서 작성한 JSON을 가져오면 사람의 분석표·통계·갤러리·epoch별 교차표가 생성된다. |
| #8 · 이미지 전처리 | 28×28 uint8 회색조 → float32 / 255 → bilinear 64×64 → R,G,B 복제 → 채널별 (x−평균)/표준편차. 평균 **(0.485, 0.456, 0.406)**, 표준편차 **(0.229, 0.224, 0.225)**, 출력 **N×3×64×64**. [구현과 주석](diagnostics/fashion.py#L79-L119) |
| #14 · 치명적 실패 패턴과 대응 | 셔츠 재현율은 17/64(26.56%). 신뢰도 80% 이상인 오답 8건 중 정답이 셔츠인 사례가 4건이다. [우선 검토 목록](results/vision/high_confidence_errors.csv) · [원인 태그 6종별 해결 조치와 검증 지표](docs/ERROR_ANALYSIS.md#실패-원인별-대응-방안) |
| #15 · 데이터 특성과 성능 저하 | 직전 20일 변동성이 낮은 112일은 잔차 GRU의 MAE가 Naive보다 0.45% 작았고, 높은 99일은 0.02% 컸다. [변동성·분기별 표](results/series/regime_metrics.csv) · [시각화](results/series/regime_mae.png) |
| #16 · LSTM과 RNN/GRU | 동일한 입력 길이 20, 은닉 크기 16, Test 350일에서 수준 예측 MAE는 RNN **0.003744**, GRU **0.003405**, LSTM **0.003832**였다. [메커니즘·장단점과 실측](docs/SERIES.md#recurrent-cells) · [전체 지표](results/series/cell_metrics.csv) |
| #18 · 태그 × 학습 곡선 | 전체 Validation 오류율은 55.3% → 35.6%. 최종 오분류 표본의 클래스 유사성 태그는 17/19 → 19/19였다. 마지막 epoch에 틀린 사례를 뽑았으므로 전체 유사 의류의 오류율을 뜻하지 않는다. [epoch별 원자료](results/review/ai_draft/tag_epoch_metrics.csv) · [오류율·손실 그림, AI 태그 초안](results/review/ai_draft/tag_epoch.png) |
| #1·#2·#12 · 지표와 불확실성 | [클래스별 정밀도·재현율·F1](results/vision/per_class.csv) · [Validation/Test macro F1](results/vision/macro_metrics.csv) · [8장·32장 paired bootstrap](results/vision/shot_budget_intervals.csv) · [환율 MAE 개선율 95% 구간 −0.288%~+0.739%](results/series/uncertainty.json) |
| #3·#11 · 편향·분산 | [수치 기준, 두 트랙의 진단 요약표, 적용한 조치와 후속 실험](docs/DIAGNOSIS.md) |
| #6·#7·#10·#13·#17 · 누수 방지 | [7/1/2 선택 이유, 경계일 예시, Train fit → 고정 transform, Look-ahead 정의와 코드 위치](docs/SERIES.md#분할-경계와-scaler-적용-순서) |
| #5·#9 · 시각화와 재현 | 아래에 각 그림의 생성 단계·상태, 모듈별 입출력과 핵심 함수를 정리했다. |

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

## 시각화 생성 시점과 상태

모두 2026-12-10에 생성했다. 시각은 KST 기준 첫 기록 커밋의 시·분이다. 실험 그림의 ‘확정’은 해당 실행에서 측정값을 확정했다는 뜻이다.

| 그림 | 생성 단계와 첫 기록 시각 | 상태 |
|---|---|---|
| [이미지 Train/Validation 손실](results/vision/loss.png) | 4가지 이미지 모델 학습 후 11시 40분 | 실측 확정 |
| [환율 손실](results/series/loss.png) · [예측과 실제](results/series/prediction.png) · [베이스라인 비교](results/series/comparison.png) | 같은 350일 평가 후 11시 39분 | 실측 확정 |
| [실제 오분류 30장](results/review/gallery.png) | Validation 오답 추출 후 11시 43분 | 원본 표본 확정, 원인 태그 없음 |
| [원인 태그별 갤러리](results/review/ai_draft/tag_gallery.png) | 같은 30장의 AI 관찰을 기록한 후 11시 43분 | AI 초안. 사람 최종본은 미생성 |
| [셀별 손실](results/series/cell_loss.png) · [변동성과 분기별 오차](results/series/regime_mae.png) | 셀 비교 및 환율 후속 분석 후 13시 16분 | 실측 확정 |
| [태그별 오류율과 학습 곡선](results/review/ai_draft/tag_epoch.png) | 대표 모델 재학습 후 13시 18분 | epoch 예측은 실측 확정, 원인 태그는 AI 초안 |

## 모듈별 입력과 출력

파일 경로의 기준은 저장소 루트다. 시계열 결과는 `results/series/`, 이미지 결과는 `results/vision/`에 저장한다.

| 모듈 | 핵심 함수 | 입력 → 주요 출력 |
|---|---|---|
| `baselines` | `load_rates, target_indices, lag_windows, forecasts` | `data/DEXUSEU.csv` → `split.json, baseline_predictions.csv, baseline_metrics.csv` |
| `series` | `RateScaler.fit/transform, fit, run` | 환율 CSV와 베이스라인 지표 → `history.csv, gru_predictions.csv, metrics.csv, selection.json` |
| `uncertainty, tuning` | `paired_gain, run` | 같은 날짜의 두 모델 예측 → `uncertainty.json`. Test 이전 환율 → `tuning.csv` |
| `cell_comparison, series_regimes` | `LevelRNN, classify, summarize` | 환율·기존 대표 모델 예측 → `cell_metrics.csv, regime_metrics.csv, regime_daily.csv` |
| `fashion, vision` | `split_ids, load_data, prepare, fit, evaluate` | Fashion-MNIST IDX와 ImageNet 가중치 → `split.csv, history.csv, metrics.csv, predictions.csv` |
| `shot_budget, validation_trace` | `eight_shot, collect` | 같은 원본·고정 분할 → `shot_budget.csv, validation_epoch_predictions.csv, validation_8shot_predictions.csv` |
| `vision_metrics` | `classification, paired_effect` | 이미지별 정답·예측 → `per_class.csv, macro_metrics.csv, shot_budget_intervals.csv, high_confidence_errors.csv` |
| `review, tag_history` | `sample_errors, validate, finalize, build` | 오분류·원본·검토 JSON·epoch 예측 → `results/review/` 아래 검토 화면, 태그별 표와 그림. AI·사람 결과 별도 저장 |
| `common, plots` | `read_csv, write_csv, write_json, loss_curves` | 실험 레코드·경로 → CSV, JSON, 손실 그래프 PNG |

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
python -m diagnostics.cell_comparison
python -m diagnostics.series_regimes

# 트랙 A. 원본·사전학습 가중치는 처음 한 번 내려받는다.
python -m diagnostics.vision
python -m diagnostics.shot_budget
python -m diagnostics.validation_trace
python -m diagnostics.vision_metrics
python -m diagnostics.review
# 현재 표본이 제공된 AI 관찰 30건과 일치할 때 실행
python -m diagnostics.review --ai-preview
python -m diagnostics.tag_history
```

학습 결과는 `results/`에, 다시 쓸 모델 가중치는 Git에서 제외한 `checkpoints/`에 저장한다. 이미지 원본은 `data/raw/`, 사전학습 가중치는 `.cache/torch/`에 캐시한다. 시계열은 포함된 CSV만으로 재실행할 수 있다. 새 실험이 오분류 표본을 변경하면 기존 관찰 메모를 재사용하지 않고 이미지를 다시 검토한다.

[계획과 평가 기준](docs/PLAN.md) · [단계별 커밋](https://github.com/mov-hyun/cdsy-a6-2-deep-learning-diagnostics/commits/main/) · [자동 테스트](https://github.com/mov-hyun/cdsy-a6-2-deep-learning-diagnostics/actions)
