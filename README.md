# LG Aimers 3기 | 온라인 채널 제품 판매량 예측

제품과 판매 채널을 나타내는 ID별로 향후 **21일의 일별 판매량**을 예측합니다. 요일 베이스라인부터 LSTM, CatBoost, DLinear, 시계열 검증 기반 앙상블까지 **독립 노트북 5개**로 구성했습니다.

## 모델링 노트북

| 노트북 | 질문 | 방법 |
| --- | --- | --- |
| [01. 요일 베이스라인](notebooks/01_seasonal_baseline.ipynb) | 최근 1주와 최근 4주의 판매 주기 중 어느 쪽이 안정적인가? | 최근 7일 반복과 같은 요일 평균 비교 |
| [02. LSTM](notebooks/02_lstm_baseline.ipynb) | 최근 판매 시퀀스에서 21일을 직접 예측할 수 있나? | 공식 LSTM 접근을 참고한 직접 다중 시점 예측 |
| [03. CatBoost](notebooks/03_catboost_lag_forecast.ipynb) | 상품 분류와 과거 판매 통계를 결합하면 어떤가? | Lag, 이동 통계, 무판매 비율, 요일 및 상품 메타데이터 |
| [04. DLinear](notebooks/04_dlinear_asymmetric_loss.ipynb) | 과소예측을 더 크게 벌점 주면 성능과 편향은 어떻게 변하나? | 동일한 DLinear에서 대칭 MSE와 비대칭 MSE 비교 |
| [05. 앙상블](notebooks/05_ensemble.ipynb) | 요일 평균과 DLinear를 함께 쓰면 최신 구간에도 이점이 있는가? | 이전 두 구간으로 비중을 정하고, 마지막 21일로 검증 |

공식 자료, 수상팀의 공개 접근, 실험별 구현 차이는 [솔루션 리뷰](docs/solution_review.md)에 정리했습니다.

## 추가 모델 후보

**TCN(Temporal Convolutional Network)**은 최근 56일의 판매량에서 며칠 단위의 변화와 여러 주에 걸친 패턴을 학습해 향후 21일을 한 번에 예측하는 실험 후보입니다. LSTM과 같은 입력·검증 조건에서 순환층과 합성곱 구조의 차이를 비교할 수 있습니다.

**N-HiTS**는 여러 시간 규모의 패턴을 결합하고, **PatchTST**는 여러 날을 묶은 패치로 긴 판매 이력을 처리합니다. 판매가 드문 상품에는 발생 확률을 따로 추정하는 **TSB**를 기준선으로 둘 수 있습니다. [모델별 가설과 검증 설계](docs/solution_review.md#추가-모델-후보)

## 대회 데이터

| 구분 | 관측 마지막 날 | 예측 기간 |
| --- | --- | --- |
| [온라인 예선 `236129`](https://dacon.io/competitions/official/236129/data) | 2023-04-04 | 2023-04-05 ~ 2023-04-25 |
| [오프라인 본선 `236156`](https://dacon.io/en/competitions/official/236156/data) | 2023-04-24 | 2023-04-25 ~ 2023-05-15 |

단계별 원본 `train.csv`, `sample_submission.csv`를 [데이터 안내](data/README.md)에 따라 배치합니다. 해당 단계의 관측 데이터만 사용합니다.

## 평가

공식 지표는 **PSFA**입니다. 각 대분류와 날짜에서 실제 판매량이 큰 제품의 오차에 더 큰 가중치를 주고, 날짜와 대분류별로 평균합니다. 이 저장소는 공개 산식 기반의 **로컬 PSFA**와 MAE, 평균 오차(예측−실제), 양수 판매일의 과소예측 비율을 함께 기록합니다. [대회 평가 규칙](https://dacon.io/competitions/official/236129/overview/rules)

01–04는 동일한 21일 검증 구간 3개를 사용합니다. 05는 앞의 두 구간을 가중치 선택에 쓰고, 마지막 구간 결과를 별도로 기록합니다. 검증 점수를 비교할 때 마지막 구간을 같은 기준으로 사용합니다.

## 실행

1. Python 환경에서 `python -m pip install -r requirements.txt`를 실행합니다.
2. 원하는 노트북을 열고 `PHASE`를 지정한 뒤 첫 셀부터 순서대로 실행합니다.
3. `runs/<대회번호>/<노트북 이름>/`에서 `validation.json`과 `submission.csv`를 확인합니다. 제출 CSV는 공식 템플릿의 ID와 날짜 순서를 그대로 따릅니다.

대회 원본 데이터의 성능 수치는 확보한 평가 결과에 맞춰 기록합니다.
