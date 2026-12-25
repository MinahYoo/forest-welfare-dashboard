# 숲BTI

2026 K-DATA SCIENCE 해커톤(한국산림복지진흥원 과제)에서 시연한 Streamlit 대시보드.
안 해 본 산림활동을 추천하고, 산림복지 프로그램을 시도별로 몇 회씩 운영할지 계산한다.

**앱: https://minahyoo-forest-welfare-dashboard-app-2wa44b.streamlit.app/**

분석 코드와 보고서는 [forest-welfare-kdata2026](https://github.com/MinahYoo/forest-welfare-kdata2026)에 있다.

## 화면

**개인 맞춤 추천**: 나이, 가구, 지역, 경험한 활동을 입력하면 안 해 본 활동을 추천하고 가까운 시설을 보여 준다.

![개인 맞춤 추천](screenshots/app_recommend.png)

**운영 최적화**: 예산, 회당 비용, 정원, 목표율에 맞춰 17개 시도의 운영 횟수를 계산한다.

![운영 최적화](screenshots/app_optimization.png)

## 모델

CatBoost로 활동 유형 6개, 시설 유형 13개를 라벨별로 학습했다. 데이터는 2024년 산림휴양·복지활동 조사다.

| | P@1 | P@2 | LRAP | Macro-F1 |
|---|---:|---:|---:|---:|
| 활동 (관심은 있지만 안 해 본 활동) | 0.681 | 0.555 | 0.843 | 0.591 |
| 시설 | - | 0.720 | 0.827 | 0.660 |

활동 추천은 경험한 활동을 뺀 인기순 추천의 P@1이 0.426이다. 활동의 P@1, P@2는 해당 활동이 하나라도 있는 5,579명 기준이다.
성능은 전체 설문 응답을 넣고 교차검증한 값이라, 일부 문항만 입력하는 앱 화면에서는 다를 수 있다.

운영 최적화는 PuLP로 풀었다. 2023년 사업비 63.21억원, 목표 인구 1% 조건에서 1,208회가 배정됐고, 같은 횟수를 인구비례로 나눴을 때보다 격차가중 커버리지(직접 정의한 지표)가 25.8% 높았다.

## 실행

Python 3.10~3.12

```bash
pip install -r requirements.txt
streamlit run app.py
```

학습된 모델과 데이터가 들어 있어 따로 받을 것은 없다. 테스트는 `python -m unittest discover -s tests`.

입력 변수, 최적화 식, 배포 방법은 [docs/TECHNICAL.md](docs/TECHNICAL.md)에 정리했다.
