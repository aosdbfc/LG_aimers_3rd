# LG Aimers 3기 | 온라인 채널 제품 판매량 예측

제품과 판매 채널을 나타내는 ID별로 향후 **21일의 일별 판매량**을 예측합니다. 요일 베이스라인부터 트리·딥러닝 모델과 간헐 수요 기준선까지 **독립 노트북 9개**로 구성했습니다.

## 모델링 노트북

| 노트북 | 질문 | 방법 |
| --- | --- | --- |
| [01. 요일 베이스라인](notebooks/01_seasonal_baseline.ipynb) | 최근 1주와 최근 4주의 판매 주기 중 어느 쪽이 안정적인가? | 최근 7일 반복과 같은 요일 평균 비교 |
| [02. LSTM](notebooks/02_lstm_baseline.ipynb) | 최근 판매 시퀀스에서 21일을 직접 예측할 수 있나? | 공식 LSTM 접근을 참고한 직접 다중 시점 예측 |
| [03. CatBoost](notebooks/03_catboost_lag_forecast.ipynb) | 상품 분류와 과거 판매 통계를 결합하면 어떤가? | Lag, 이동 통계, 무판매 비율, 요일 및 상품 메타데이터 |
| [04. DLinear](notebooks/04_dlinear_asymmetric_loss.ipynb) | 과소예측을 더 크게 벌점 주면 성능과 편향은 어떻게 변하나? | 동일한 DLinear에서 대칭 MSE와 비대칭 MSE 비교 |
| [05. 앙상블](notebooks/05_ensemble.ipynb) | 요일 평균과 DLinear를 함께 쓰면 최신 구간에도 이점이 있는가? | 이전 두 구간으로 비중을 정하고, 마지막 21일로 검증 |
| [06. TCN](notebooks/06_tcn.ipynb) | LSTM과 같은 56일 입력에서 예측 주차별로 차이가 나는가? | 확장 인과 합성곱으로 21일 직접 예측 |
| [07. N-HiTS](notebooks/07_nhits.ipynb) | 여러 시간 해상도를 결합하면 3주 차 예측에 도움이 되는가? | Max pooling, 잔차 블록, 계층적 보간 |
| [08. PatchTST](notebooks/08_patchtst.ipynb) | 56일과 112일 중 어느 쪽의 판매 이력이 유용한가? | 7일 패치와 Transformer, 이전 두 구간으로 입력 길이 선택 |
| [09. TSB](notebooks/09_tsb_intermittent.ipynb) | 판매가 드문 상품에서 무판매일 과다 예측을 줄일 수 있는가? | 판매 확률 × 판매 시 수량, 4주 요일 평균과 비교 |

공식 자료, 수상팀의 공개 접근, 실험별 구현 차이는 [솔루션 리뷰](docs/solution_review.md)에 정리했습니다.

## 추가 모델 후보

06–09 노트북은 각각 모델 구현과 검증, 제출 CSV 생성을 담고 있습니다. 신경망 모델은 같은 관측 경계와 학습 파이프라인을 사용합니다. TSB는 판매가 드문 상품에 대해 무판매일의 과다 예측을 별도로 집계합니다. [모델별 검증 방법](docs/solution_review.md#추가-모델-후보)

## 대회 데이터

| 구분 | 관측 마지막 날 | 예측 기간 |
| --- | --- | --- |
| [온라인 예선 `236129`](https://dacon.io/competitions/official/236129/data) | 2023-04-04 | 2023-04-05 ~ 2023-04-25 |
| [오프라인 본선 `236156`](https://dacon.io/en/competitions/official/236156/data) | 2023-04-24 | 2023-04-25 ~ 2023-05-15 |

단계별 원본 `train.csv`, `sample_submission.csv`를 [데이터 안내](data/README.md)에 따라 배치합니다. 해당 단계의 관측 데이터만 사용합니다.

## 평가

공식 지표는 **PSFA**입니다. 각 대분류와 날짜에서 실제 판매량이 큰 제품의 오차에 더 큰 가중치를 주고, 날짜와 대분류별로 평균합니다. 이 저장소는 공개 산식 기반의 **로컬 PSFA**를 전체와 예측 주차별로 기록합니다. MAE, 평균 오차(예측−실제), 양수 판매일의 과소예측 비율, 무판매일의 양수 예측 비율도 함께 저장합니다. [대회 평가 규칙](https://dacon.io/competitions/official/236129/overview/rules)

노트북은 기본적으로 같은 21일 검증 구간 3개를 사용합니다. 앙상블은 앞의 두 구간에서 모델 가중치를, PatchTST는 입력 길이를 선택합니다. 마지막 구간을 모델 비교 기준으로 사용합니다.

## 실행

1. Python 환경에서 `python -m pip install -r requirements.txt`를 실행합니다.
2. 원하는 노트북을 열고 `PHASE`를 지정한 뒤 첫 셀부터 순서대로 실행합니다.
3. `runs/<대회번호>/<노트북 이름>/`에서 `validation.json`과 `submission.csv`를 확인합니다. 제출 CSV는 공식 템플릿의 ID와 날짜 순서를 그대로 따릅니다.

대회 원본 데이터의 성능 수치는 확보한 평가 결과에 맞춰 기록합니다.
