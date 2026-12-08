# 대회 데이터 준비

권한이 있는 대회 페이지의 데이터 탭에서 파일을 받아 아래 경로에 둡니다. 예선과 본선은 학습·예측 날짜와 메타데이터가 다릅니다.

| 대회 | 필요한 파일 위치 | 공식 데이터 페이지 |
| --- | --- | --- |
| 예선 | `data/236129/train.csv`, `data/236129/sample_submission.csv` | [DACON 236129](https://dacon.io/competitions/official/236129/data) |
| 본선 | `data/236156/train.csv`, `data/236156/sample_submission.csv` | [DACON 236156](https://dacon.io/en/competitions/official/236156/data) |

학습 데이터의 날짜 열은 일별 판매량입니다. 예선은 2022-01-01~2023-04-04, 본선은 2022-01-01~2023-04-24의 관측치를 사용합니다. 본선에는 `쇼핑몰` 컬럼이 추가됩니다. 같은 제품 코드가 여러 판매 채널에 등장할 수 있으므로 시계열의 식별 키는 `ID`로 유지합니다.

`sales.csv`, `brand_keyword_cnt.csv`, `product_info.csv`는 대회에서 추가로 제공한 자료입니다. 현재 노트북의 필수 입력은 `train.csv`와 `sample_submission.csv` 두 개입니다. 데이터 원본과 실행 결과는 로컬에 저장합니다.

[예선 데이터 누수 규칙](https://dacon.io/competitions/official/236129/talkboard/408964) · [본선 데이터 누수 규칙](https://dacon.io/en/competitions/official/236156/talkboard/409573)
