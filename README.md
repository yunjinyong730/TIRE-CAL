# TIRE-CAL
### Physics-Guided AI Virtual Tire Sensor

**타이어 물리 시뮬레이션과 AI 기반 센서 보정을 결합하여, 차량 센서 및 휠별 토크 정보로부터 타이어 종방향 힘을 추정하는 가상 센서 시스템**

`Python` `PyTorch` `SciPy` `NumPy` `C++` `Arduino` `FastAPI`

---

## 1. Background & Objective

### 개발 배경

타이어는 차량과 노면이 직접 접촉하는 부분으로, 타이어에 작용하는 힘은 차량의 가속, 제동 및 주행 안정성에 영향을 미친다.

하지만 실제 차량에서 타이어에 작용하는 힘을 직접 측정하기 위해서는 별도의 계측 장비가 필요하다. 기존 차량 센서를 활용하여 이를 간접적으로 추정할 수 있지만, 센서의 측정 오차가 최종 추정 결과의 정확도를 저하시킬 수 있다.

특히 휠의 회전 속도를 미분하여 회전 가속도를 계산하는 과정에서는 작은 센서 노이즈도 크게 증폭될 수 있다.

이에 석사 과정에서 연구한 **센서 보정 및 모델 경량화 기술을 타이어 도메인에 적용**하고자 하였다.

### 프로젝트 목표

- 타이어 물리 모델 기반 가상 차량 시험 환경 구축
- AI 기반 차량 센서 측정 오차 보정
- 물리 모델과 AI를 결합한 타이어 힘 추정
- 실제 타이어 시험 데이터 기반 물리 모델 정합성 개선
- 미학습 주행 환경에 대한 모델 일반화 성능 확보
- 제한된 하드웨어 환경을 고려한 추론 최적화

최종적으로 별도의 타이어 힘 측정 센서 없이, 기존 차량 센서 및 ECU에서 확보 가능한 정보를 활용하는 가상 센서(Virtual Sensor)를 구현하고자 하였다.


## 2. Key Results

| 평가 항목 | 비교 기준 | 개선 모델 | 감소율 |
|:---|---:|---:|---:|
| 타이어 힘 RMSE (가상 시험) | 131.48 N | 45.19 N | **65.6%** |
| 휠 각가속도 RMSE | 31.28 rad/s² | 6.35 rad/s² | **79.7%** |
| 신규 OOD 힘 RMSE (V1 → V2) | 123.23 N | 108.69 N | **11.8%** |
| 신규 OOD 최대오차 (V1 → V2) | 2,665.19 N | 797.03 N | **70.1%** |
| KIT 실측 곡선 RMSE | 873.54 N | 121.74 N | **86.1%** |
| KIT 미학습 하중 RMSE | 873.54 N | 147.19 N | **83.2%** |
| 모델 파라미터 수 | 29,539 | 7,147 | **75.8%** |
| 가중치 관련 배열 크기 | 115.39 KiB | 7.27 KiB | **93.7%** |

RMSE(Root Mean Square Error)는 실제값과 예측값 사이의 오차를 나타내는 지표로, 값이 작을수록 실제값에 가까운 예측을 수행했다는 의미이다.

차량용 가상 센서의 성능은 가상 주행 시험을 통해 평가하였으며, KIT 실측 곡선 성능은 실제 타이어 시험 데이터를 활용한 별도 모델의 평가 결과이다.


## 3. System Architecture

```mermaid
flowchart TD
    A["KIT Measured Data"]
    B["Physical Model Parameter Fitting"]
    C["Virtual Tire Simulation<br/>Magic Formula / Brush / KIT"]
    D["Virtual Vehicle Sensor Data<br/>Wheel Speed / IMU / Torque"]
    E["Sensor Error Injection<br/>Noise / Bias / Drift / Dropout"]
    R["Vehicle Sensor & ECU Data<br/>실차 적용 시 확보할 입력 신호"]
    F["AI Sensor Calibration"]
    G["Wheel Dynamics"]
    H["Residual Learning"]
    I["Virtual Tire Force Sensor<br/>FL / FR / RL / RR"]
    J["Dashboard"]
    K["Edge Deployment"]

    A --> B --> C --> D --> E --> F
    R -.-> F
    F --> G
    F --> H
    G --> I
    H --> I
    I --> J
    I --> K

    style F fill:#f47726,color:#111
    style H fill:#f47726,color:#111
    style I fill:#f47726,color:#111
```

전체 시스템은 크게 다음 네 가지 과정으로 구성된다.

**① Virtual Tire Simulation**

타이어 및 차량의 물리적 거동을 구현하여 다양한 주행 환경에서의 센서 데이터와 타이어 힘 데이터를 생성한다.

**② AI Sensor Calibration**

실제 센서에서 발생할 수 있는 노이즈, 편향, 드리프트 및 결측을 모사하고, AI 모델을 통해 센서 측정 오차를 보정한다.

**③ Physics-Guided Force Estimation**

보정된 센서 데이터를 물리 모델에 적용하여 타이어 힘을 계산하고, 물리 모델이 충분히 설명하지 못하는 오차를 AI로 추가 보정한다.

**④ Edge Deployment**

실제 차량과 같이 연산 자원이 제한된 환경을 고려하여 모델 경량화 및 C++ 기반 추론 엔진을 구현한다.

추론 과정에서는 실제 차량에서 직접 확보하기 어려운 노면 마찰계수, 타이어 수직 하중 및 타이어 힘 정답을 입력으로 사용하지 않도록 설계하였다.

단, 실제 차량 적용을 위해서는 휠별 구동·제동 토크 정보와 차량 파라미터를 확보해야 한다.


## 4. Virtual Tire Simulation

![Virtual Test Bench](docs/screenshots/virtual-test.png)

### 가상 차량 시험 환경

실제 차량을 이용하여 다양한 주행 및 센서 오류 조건을 반복적으로 시험하기에는 시간과 비용 측면의 제약이 존재한다.

이에 Magic Formula(Pacejka) 및 Brush Model 기반의 4륜 차량 동역학 시뮬레이터를 구현하였다.

Magic Formula는 타이어와 노면 사이에서 발생하는 힘을 수학적으로 표현한 대표적인 타이어 모델이며, Brush Model은 타이어 접촉부의 변형과 마찰을 기반으로 힘을 계산하는 물리 모델이다.

### 주요 기능

- 100 Hz 기반 차량 센서 데이터 생성 (초당 100회)
- 가속, 제동, 노면 변화 및 하중 이동 시뮬레이션
- 차량 질량, 초기 속도, 노면 마찰계수 설정
- 센서 Noise, Bias, Drift, Scale Error 및 결측 모사
- 4개 휠별 종방향 힘 추정
- KIT 실제 시험 데이터 기반 타이어 모델 적용

### Dashboard 설명

| 화면 구성 | 설명 |
|:---|:---|
| Test Configuration | 차량, 노면, 센서 오류 및 AI 모델 등 시험 조건 설정 |
| Wheel Force Monitor | 차량의 앞·뒤, 좌·우 4개 타이어에 작용하는 힘 표시 |
| Longitudinal Tire Force | 시간에 따른 실제 가상 기준 힘과 모델별 추정 힘 비교 |
| Wheel Angular Acceleration | 센서 보정 전후 휠 회전 가속도 비교 |
| Force Error Comparison | 비교 모델별 타이어 힘 RMSE 표시 |

Wheel Force Monitor의 FL, FR, RL, RR은 각각 차량의 앞좌측, 앞우측, 뒤좌측, 뒤우측 타이어를 의미한다.

타이어 힘의 양수는 구동 방향, 음수는 제동 방향의 힘을 나타낸다.

Longitudinal Tire Force 그래프에서는 시뮬레이터에서 생성한 기준값과 센서 보정 전후의 예측값을 비교할 수 있다. 예측 곡선이 기준 곡선에 가까울수록 타이어 힘을 정확하게 추정한 것이다.

또한 Replay 기능을 통해 시간에 따른 타이어 힘의 변화를 확인할 수 있으며, 시험 결과는 CSV 형태로 추출할 수 있다.

이를 통해 실제 차량 시험 없이도 다양한 조건에서 알고리즘의 성능과 한계를 반복적으로 확인할 수 있도록 구성하였다.

※ 화면은 개별 가상 시험의 실행 예시이며, 대표 성능은 아래 독립 평가 결과를 기준으로 한다.


## 5. AI Sensor Calibration & Force Estimation

![Model Validation](docs/screenshots/model-validation.png)

### 센서 보정이 필요한 이유

타이어 힘을 추정하기 위해서는 휠의 회전 속도뿐만 아니라 회전 속도가 시간에 따라 얼마나 빠르게 변하는지를 나타내는 각가속도가 필요하다.

각가속도는 휠 속도 센서의 측정값을 미분하여 계산할 수 있다.

그러나 측정값에 작은 노이즈가 존재하더라도 미분 과정에서 오차가 크게 증폭될 수 있으며, 이는 최종 타이어 힘 추정 오차로 이어진다.

따라서 단순히 타이어 힘을 예측하는 AI 모델을 개발하는 것이 아니라, 예측에 사용되는 센서 데이터의 신뢰성을 먼저 확보하고자 하였다.

### AI Sensor Calibration

최근 21개 시점의 센서 데이터를 활용하는 경량 시계열 MLP 기반 보정 모델을 구현하였다.

입력 데이터는 다음과 같다.

- Wheel Speed: 타이어의 회전 속도
- IMU: 차량의 가속도 등 관성센서 정보
- Drive Torque: 타이어를 회전시키는 구동 토크
- Brake Torque: 타이어의 회전을 감소시키는 제동 토크
- Validity Mask: 센서 데이터의 정상 수신 여부

시간에 따른 센서 변화와 센서 간 관계를 학습하여 휠 각속도 및 각가속도를 보정하도록 설계하였다.

### Physics-Guided Residual Learning

보정된 센서 데이터를 Wheel Dynamics에 적용하여 타이어 종방향 힘을 추정하였다.

휠 회전 동역학은 다음과 같이 표현할 수 있다.

$$J_w\dot{\omega}$$
=
T_{drive}-T_{brake}-R_eF_x-T_{loss}
$$

이를 타이어 종방향 힘에 대해 정리하면 다음과 같다.

$$
F_x=
\frac{T_{drive}-T_{brake}-J_w\dot{\omega}-T_{loss}}{R_e}
$$

| 변수 | 의미 |
|:---|:---|
| J_w | 휠의 회전 관성 |
| ω̇ | 휠 각가속도 |
| T_drive | 구동 토크 |
| T_brake | 제동 토크 |
| T_loss | 회전 과정에서 발생하는 저항 토크 |
| R_e | 타이어 유효 구름 반경 |
| F_x | 추정하고자 하는 타이어 종방향 힘 |

물리 모델을 통해 기본적인 타이어 힘을 계산한 후, 단순화된 물리 모델에서 발생하는 오차를 Residual Learning으로 추가 보정하였다.

$$
\hat{F}_x=F_{physics}+\Delta F_{AI}
$$

Residual Learning은 AI가 전체 타이어 힘을 처음부터 예측하는 것이 아니라, 기존 물리 모델의 예측값과 실제값 사이의 차이만 학습하는 방식이다.

이를 통해 물리 모델의 해석 가능성을 유지하면서 데이터 기반 AI 모델의 장점을 활용하고자 하였다.

### Performance

학습 및 검증에 사용하지 않은 24회의 독립 가상 시험을 통해 성능을 평가하였다.

| Model | RMSE (N) |
|:---|---:|
| Raw Dynamics | 131.48 |
| Causal Filter + Dynamics | 45.82 |
| AI Calibration + Dynamics | 45.36 |
| **TIRE-CAL V1** | **45.19** |

### Dashboard 설명

상단에는 전체 시험 횟수, 타이어 힘 RMSE 및 기존 모델 대비 개선율을 표시하였다.

하단에서는 센서 오류 및 주행 조건별 성능을 비교할 수 있다.

| Scenario | 평가 목적 |
|:---|:---|
| Nominal | 정상 센서 환경에서의 추정 정확도 |
| Noise | 무작위 센서 측정 오차 대응 |
| Drift | 시간에 따라 누적되는 센서 오차 대응 |
| Dropout | 센서 데이터 일시적 결측 대응 |
| Braking | 급격한 제동 과정에서의 추정 정확도 |
| Road Transition | 주행 중 노면 마찰 특성이 변하는 환경 |
| Split μ | 좌우 타이어의 노면 마찰계수가 다른 환경 |
| Unseen Tire | 학습하지 않은 타이어 물리 모델 |

Raw Dynamics 대비 타이어 힘 RMSE를 **65.6%**, 휠 각가속도 RMSE를 **79.7%** 감소시켰다.

이는 센서 측정 오차가 최종 타이어 힘 추정에 영향을 미치며, 센서 보정을 통해 이를 개선할 수 있음을 보여준다.

다만 전통적인 Causal Filter 대비 추가 개선율은 1.4% 수준이었다. 8개 시험 시나리오 중 7개에서 더 낮은 RMSE를 확인하였으며, 일부 미학습 환경에서는 기존 필터가 더 우수하였다.


## 6. OOD Robustness

![OOD Robustness](docs/screenshots/ood-robustness.png)

### 미학습 환경에서의 성능 검증

실제 차량에서는 차량 질량, 타이어 상태, 노면 및 센서 특성이 지속적으로 변화할 수 있다.

따라서 특정 환경에서 높은 정확도를 확보하는 것뿐만 아니라, 학습하지 않은 환경에서도 안정적인 성능을 유지하는 것이 중요하다.

OOD(Out-of-Distribution)는 모델이 학습하는 과정에서 충분히 경험하지 못한 데이터 또는 환경을 의미한다.

이를 개선하기 위해 Domain Randomization을 적용하였다.

Domain Randomization은 학습 데이터를 생성할 때 시뮬레이션의 물리적 조건과 센서 특성을 다양하게 변경하여 특정 환경에 대한 과적합을 줄이는 방법이다.

### 학습 환경 확장

| 항목 | V1 | V2 |
|:---|---:|---:|
| 학습 시험 횟수 | 45 | 110 |
| 검증 시험 횟수 | 10 | 25 |
| 평가 시험 횟수 | 24 | 36 |
| 차량 질량 | 1,500~2,100 kg | 1,250~2,450 kg |
| 초기 주행 속도 | 65~105 km/h | 40~115 km/h |
| 노면 마찰계수 | 0.32~0.98 | 0.18~1.0 |

또한 Brush Model을 학습 데이터 생성에서 제외하여 학습하지 않은 타이어 물리 모델에 대해서도 성능을 평가하였다.

### Performance

| Model | 신규 OOD RMSE (N) |
|:---|---:|
| Raw Dynamics | 250.76 |
| Causal Filter | 128.26 |
| TIRE-CAL V1 | 123.23 |
| **TIRE-CAL V2 (FP32)** | **105.98** |
| TIRE-CAL V2 (INT8 Weight) | 108.69 |

### Dashboard 설명

- Fresh OOD Runs: 신규 미학습 시험 12회
- Fresh RMSE: 신규 시험에서의 타이어 힘 추정 오차
- Fresh vs V1: 기존 모델 대비 신규 OOD 성능 개선율
- Legacy OOD vs V1: 기존 OOD 시험에서의 성능 변화
- Worst-case Error: 전체 시험 중 가장 크게 발생한 예측 오차

좌측 그래프에서는 기존 및 신규 OOD 조건에서 V1과 V2 모델의 평균적인 오차를 비교하고, 우측 그래프에서는 순간적으로 발생한 최대오차를 비교한다.

평균 오차가 작더라도 특정 시점에서 매우 큰 오차가 발생한다면 차량 상태 추정의 신뢰성이 저하될 수 있다. 따라서 평균적인 정확도뿐만 아니라 최대오차도 함께 평가하였다.

경량화된 V2 양자화 모델에서도 V1 대비 신규 OOD 환경의 RMSE를 **11.8%**, 최대오차를 **70.1%** 감소시켰다.

다만 기존 OOD 조건에서는 약 4%의 성능 저하가 발생하였다. 이를 통해 모델 경량화와 조건별 일반화 성능 사이의 Trade-off를 확인하였다.


## 7. KIT Measured Data Validation

![KIT Measured Data](docs/screenshots/kit-measured.png)

### 실제 타이어 시험 데이터 활용

시뮬레이션으로 생성한 데이터만을 활용할 경우, 구현한 물리 모델과 실제 타이어의 거동 사이에 차이가 존재할 수 있다.

이를 보완하기 위해 독일 KIT(Karlsruhe Institute of Technology)에서 공개한 실제 타이어 시험 데이터를 활용하였다.

### Dataset

| 항목 | 내용 |
|:---|:---|
| Research Institute | Karlsruhe Institute of Technology |
| Test Bench | Inner Drum Test Bench |
| Tire | 205/55 R17 Summer Tire |
| Road Surface | Dry Asphalt |
| Inflation Pressure | 2.4 bar |
| Vertical Load | 1,250 / 4,000 / 6,000 N |
| Test Runs | 종방향 시험 12회 |
| Measurement Points | 365개 |
| Data Format | TYDEX |

데이터에는 실제 타이어 시험에서 측정한 종방향 힘, 횡방향 힘, 수직 하중, 슬립률 및 휠 회전 속도 등이 포함되어 있다.

TYDEX 형식의 데이터를 직접 처리하기 위한 파서를 구현하였으며, 좌표계에 따른 중복 데이터를 제거하고 각 측정 변수의 Scaling Factor를 적용하였다.

### Physical Model Calibration

타이어 힘에 영향을 미치는 주요 변수 중 하나는 슬립률(Slip Ratio)이다.

슬립률은 차량의 실제 이동 속도와 타이어 회전으로 계산한 이동 속도 사이의 차이를 나타낸다.

예를 들어 차량이 급제동하는 경우에는 차량이 이동하는 속도보다 타이어의 회전 속도가 느려지면서 슬립이 발생한다.

이러한 슬립률과 타이어 힘 사이의 비선형적인 관계를 표현하기 위해 Pacejka Magic Formula를 활용하였다.

$$
F_x=D\sin
\left(
C\arctan
\left[
B\kappa-E(B\kappa-\arctan(B\kappa))
\right]
\right)
$$

여기서 κ는 슬립률이며, B, C, D, E는 타이어 특성 곡선의 형태를 결정하는 파라미터이다.

기존 물리 모델은 일반적인 타이어 파라미터를 사용하므로 실제 시험에서 측정한 타이어의 특성을 충분히 반영하지 못할 수 있다.

이에 타이어 수직 하중에 따른 비선형적인 특성 변화를 추가하고, SciPy 기반 비선형 최적화를 통해 실제 시험 데이터에 적합한 파라미터를 식별하였다.

### Dashboard 설명

상단에서는 전체 계측점 수와 실제 시험 회차 및 미학습 하중에서의 평가 결과를 확인할 수 있다.

좌측 Force-Slip Curve 그래프에서는 실제 타이어 시험 데이터와 물리 모델 및 AI 모델의 예측 결과를 비교할 수 있다.

- X축: 타이어 슬립률(%)
- Y축: 타이어 종방향 힘(N)
- 회색 측정점: KIT에서 제공한 실제 타이어 시험 데이터
- 주황색 곡선: 기존 물리 모델
- 파란색 곡선: 실제 데이터 기반 최적화 물리 모델
- 초록색 곡선: 물리 모델과 AI 잔차 학습을 결합한 모델

기존 물리 모델은 실제 계측값과 차이가 발생하지만, 파라미터 최적화 이후에는 실제 측정점에 가까운 곡선이 형성되는 것을 확인할 수 있다.

우측에서는 동일한 시험 조건에서 비교 모델별 RMSE와 식별된 타이어 물리 파라미터를 확인할 수 있다.

평가 데이터와 시험 회차를 직접 선택하여 각 모델의 예측 결과를 비교할 수 있도록 구성하였다.


## 8. Sim-to-Real & Load OOD Evaluation

![KIT Validation Results](docs/screenshots/kit-validation.png)

### 실제 데이터 기반 모델 일반화 검증

단순히 실제 시험 데이터에 물리 모델을 적합하는 것만으로는 새로운 환경에서도 정확한 예측이 가능한지 판단하기 어렵다.

따라서 학습 과정에서 사용하지 않은 실제 시험 데이터를 대상으로 두 가지 평가를 수행하였다.

**① Repeat Test**

동일한 하중에서 반복적으로 수행된 시험 중 일부 시험 회차를 학습에서 제외하고 평가하였다.

동일 시험 내의 인접 측정점이 학습과 평가에 동시에 포함되는 데이터 누수를 방지하기 위함이다.

**② Leave-One-Load-Out**

특정 하중에 해당하는 데이터를 모두 학습에서 제외하고, 해당 하중에서의 예측 성능을 평가하였다.

예를 들어 1,250 N과 4,000 N 조건만 학습한 후, 학습하지 않은 6,000 N 조건에서 성능을 평가하는 방식이다.

이를 통해 새로운 타이어 하중 조건에 대한 일반화 성능을 확인하고자 하였다.

### Model Comparison

| Model | 설명 |
|:---|:---|
| Nominal Physics | 기존 시뮬레이터의 물리 모델 |
| Scale-only Fit | 최대 타이어 힘 관련 계수만 최적화 |
| Load-aware Physics | 하중 의존성을 고려한 물리 모델 최적화 |
| Simulation-only AI | 가상 데이터만으로 학습한 AI |
| Fine-tuned AI | 가상 데이터 학습 후 실제 데이터로 추가 학습한 AI |
| Hybrid Curve AI | 최적화 물리 모델과 잔차 학습을 결합한 AI |

### Performance

| Model | Repeat Test RMSE (N) | Load OOD RMSE (N) |
|:---|---:|---:|
| Nominal Physics | 873.54 | 873.54 |
| Scale-only Fit | 355.47 | 357.77 |
| Load-aware Physics | 126.41 | 150.01 |
| Simulation-only AI | 880.86 | 880.86 |
| Fine-tuned AI | 134.57 | 204.77 |
| **Hybrid Curve AI** | **121.74** | **147.19** |

기존 물리 모델 대비 반복 시험에서 RMSE를 **86.1%**, 미학습 하중에서 **83.2%** 감소시켰다.

### Sim-to-Real Transfer Learning

Sim-to-Real은 시뮬레이션에서 학습한 모델을 실제 데이터 환경으로 이전하는 방법이다.

가상 타이어 특성 곡선으로 사전학습한 MLP에 실제 KIT 시험 데이터를 활용하여 Fine-tuning(추가 학습)을 수행하였다.

이를 통해 실제 데이터를 사용하지 않은 AI 모델과 실제 데이터로 추가 학습한 모델 사이의 성능 차이를 비교하였다.

| 평가 조건 | Simulation-only AI | Fine-tuned AI | 감소율 |
|:---|---:|---:|---:|
| Repeat Test | 880.86 N | 134.57 N | **84.7%** |
| Load OOD | 880.86 N | 204.77 N | **76.8%** |

### Dashboard 설명

상단 Grouped Validation 표에서는 시험 회차 및 하중별로 6개 모델의 성능을 비교할 수 있다.

하단 좌측 Sim-to-Real Curve Transfer 그래프에서는 가상 데이터로 학습한 모델과 실제 데이터로 추가 학습한 모델의 성능 차이를 확인할 수 있다.

하단 우측 KIT-informed Virtual Vehicle 그래프에서는 실제 KIT 데이터로 식별한 타이어 물리 모델을 가상 차량 시뮬레이터에 적용한 결과를 확인할 수 있다.

### Result Analysis

이번 실험에서는 대부분의 성능 향상이 AI 모델 자체보다 물리 모델 파라미터 최적화 과정에서 발생하였다.

최적화된 물리 모델에 Residual Learning을 추가한 경우 반복 시험에서 3.7%, 미학습 하중에서 1.9%의 추가적인 RMSE 감소를 확인하였다.

또한 실제 KIT 특성을 반영한 가상 차량 시험에서는 기존 Causal Filter가 가장 우수한 성능을 보였다.

이를 통해 모든 조건에서 복잡한 AI 모델이 우수한 것은 아니며, 물리 모델의 정합성 확보와 데이터 특성에 따른 모델 선택이 중요함을 확인하였다.

※ KIT 데이터는 시험 후 처리된 실제 타이어 특성 곡선이다. 해당 평가는 실제 차량의 시간 동기화된 IMU 및 토크 데이터를 이용한 가상 센서 검증과는 구분된다.

Dataset: [KIT Tire Force Transmission Characteristics](https://doi.org/10.35097/p0rr2jc5wmf0drf8)


## 9. Edge AI Optimization

![Edge Deployment](docs/screenshots/edge-deployment.png)

### 모델 경량화

실제 차량의 ECU 및 임베디드 시스템에서는 일반적인 PC나 GPU와 비교하여 메모리 및 연산 자원에 제약이 존재한다.

따라서 정확도뿐만 아니라 모델 크기, 연산량 및 추론 지연시간도 함께 고려할 필요가 있다.

기존에 연구 과정에서 활용했던 Arduino Nano 33 BLE Sense 환경에서의 추론을 고려하여 모델 경량화를 수행하였다.

기존 V1의 센서 보정 모델과 잔차 예측 모델을 하나의 경량 MLP로 통합하였다.

```text
Input Features (278)
        ↓
Hidden Layer (24)
        ↓
Hidden Layer (16)
        ↓
Output (3)
 ├─ 휠 각속도 보정값
 ├─ 휠 각가속도 보정값
 └─ 타이어 힘 잔차 보정값
```

### Optimization Methods

| 적용 기술 | 적용 목적 |
|:---|:---|
| Model Compression | 모델 구조 단순화 및 파라미터 감소 |
| Weight Quantization | FP32 가중치를 INT8로 변환하여 저장 공간 감소 |
| Weight Sharing | 4개 타이어에 동일한 모델을 적용하여 중복 메모리 사용 방지 |
| Ring Buffer | 최근 센서 데이터만 효율적으로 저장 |
| Static Memory Allocation | 추론 중 동적 메모리 할당 방지 |
| Native C++ | 별도의 AI 프레임워크 없이 실행 가능한 추론 엔진 구현 |

### Performance

| Metric | V1 | V2 |
|:---|---:|---:|
| Parameters | 29,539 | **7,147** |
| Learned Arrays | 115.39 KiB | **7.27 KiB** |
| Weight Precision | FP32 | INT8 |
| Activation Precision | FP32 | FP32 |

모델 파라미터 수를 **75.8%**, 학습 가중치 및 관련 배열 크기를 **93.7%** 감소시켰다.

INT8 Weight Quantization은 기존 32비트 실수 형태의 가중치를 8비트 정수 형태로 압축하여 저장하는 방식이다. 본 프로젝트에서는 가중치를 INT8로 저장하고 활성화 연산에는 FP32를 사용하는 혼합 정밀도 방식을 적용하였다.

### Dashboard 설명

상단에서는 모델 파라미터 수, 가중치 관련 배열 크기 및 모델 연산량(MAC)을 확인할 수 있다.

좌측 Model Footprint 그래프는 V1 모델, V2 FP32 모델 및 V2 INT8 가중치 모델의 크기를 비교한다.

우측 Deployment Verification에서는 Python과 C++로 각각 구현한 추론 엔진이 동일한 입력에 대해 얼마나 유사한 결과를 출력하는지 확인할 수 있다.

| 검증 항목 | 결과 |
|:---|---:|
| 비교 출력 수 | 1,120개 |
| 최대 출력 차이 | 0.00147 N |
| 출력 RMSE | 0.000433 N |
| Native C++ Parity Test | PASS |

Python과 C++ 추론 결과 사이의 차이가 매우 작음을 확인하여, 구현된 C++ 추론 엔진이 기존 Python 모델의 출력을 재현할 수 있음을 검증하였다.

Arduino 배포용 펌웨어 및 USB Serial 기반 성능 측정 코드도 구현하였다.

단, 위 모델 크기는 학습 관련 배열 기준이며 전체 펌웨어 크기 또는 실제 RAM 사용량은 아니다. 실제 Arduino 보드에서의 실행 성능은 별도 측정이 필요하다.


## 10. Runtime Profile

![Runtime Profile](docs/screenshots/runtime-profile.png)

### 실시간 추론 성능 평가

센서 데이터는 100 Hz 주기로 입력되므로, 실시간 처리를 위해서는 한 번의 데이터 처리 과정이 다음 데이터가 입력되기 전인 10 ms 이내에 완료되어야 한다.

이를 확인하기 위해 CPU 1 Thread 환경에서 4개 휠에 대한 V1 추론을 300회 반복하여 지연시간을 측정하였다.

### Evaluation Metrics

| Metric | 설명 |
|:---|:---|
| Mean Latency | 평균적인 추론 소요 시간 |
| P99 Latency | 전체 추론 중 99%가 완료되는 시간 |
| Max Latency | 가장 오래 걸린 추론 시간 |
| Deadline Miss | 10 ms 처리 제한을 초과한 횟수 |

### Performance

| Metric | Model Only | Feature + Model |
|:---|---:|---:|
| Mean Latency | 0.100 ms | 0.427 ms |
| P99 Latency | 0.221 ms | 0.756 ms |
| Max Latency | 0.262 ms | 1.556 ms |
| Deadline Miss (10 ms) | 0 | 0 |

### Dashboard 설명

상단에서는 100 Hz 실시간 처리 조건에서의 P99 지연시간, Deadline Miss 횟수, 모델 파라미터 수 및 모델 파일 크기를 확인할 수 있다.

하단에서는 AI 모델 자체의 실행시간과 센서 데이터 전처리를 포함한 전체 추론 실행시간을 구분하여 비교할 수 있다.

모델 자체의 추론이 빠르더라도 전처리 과정에서 많은 시간이 소요된다면 실시간 처리 조건을 만족하기 어려울 수 있기 때문에 전체 처리 과정에 대한 실행시간을 함께 측정하였다.

전처리와 모델 추론을 포함한 평균 실행시간은 0.427 ms, P99 실행시간은 0.756 ms였으며, 지정된 300회 시험에서 10 ms 처리 주기 초과는 발생하지 않았다.

이를 통해 PC 기반 시험 환경에서 100 Hz 실시간 처리가 가능함을 확인하였다.

※ 해당 결과는 CPU 기반 측정 결과이며, 실제 Arduino 또는 차량용 ECU의 지연시간은 아니다. 센서 및 CAN 통신에 소요되는 시간도 포함하지 않는다.


## 11. Project Structure

```text
TIRE-CAL/
├── tirecal/          # 물리 시뮬레이션, AI 학습 및 평가
│   ├── sim.py        # 타이어 및 차량 동역학
│   ├── features.py   # 센서 데이터 전처리
│   ├── model.py      # 센서 보정 및 타이어 힘 추정
│   ├── train.py      # AI 모델 학습
│   ├── evaluate.py   # 성능 평가
│   ├── v2.py         # 경량 모델 및 OOD 학습
│   ├── kit.py        # KIT 데이터 분석 및 모델 최적화
│   └── kit_sim.py    # KIT 기반 가상 차량 시험
├── deployment/       # Arduino 및 C++ 추론 엔진
├── artifacts/        # 학습 모델 및 정량적 실험 결과
├── data/             # KIT 타이어 시험 데이터
├── web/              # 엔지니어링 대시보드
├── tests/            # 자동화 테스트
├── docs/             # 기술 문서 및 대시보드 이미지
├── app.py            # API 서버
├── run.py            # 대시보드 실행
└── requirements.txt
```


## 12. Getting Started

Python 3.9–3.12 환경을 권장한다.

```bash
git clone https://github.com/yunjinyong730/TIRE-CAL.git
cd TIRE-CAL

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python run.py
```

서버 실행 후 아래 주소로 접속하면 된다.

http://127.0.0.1:8000

학습된 모델과 평가 결과가 포함되어 있어 별도의 학습 없이 실행 가능하다.

Dark Theme 및 Light Theme를 지원하며, 시뮬레이션 조건 설정, 모델별 성능 비교 및 실험 결과 추출이 가능하다.

### Reproducibility

```bash
# V1 모델 학습 및 평가
python -m tirecal.train
python -m tirecal.evaluate

# V2 경량 모델 학습 및 OOD 평가
python -m tirecal.v2
python -m tirecal.benchmark_v2

# KIT 실제 타이어 시험 데이터 분석
python -m tirecal.kit

# KIT 기반 가상 차량 시험
python -m tirecal.kit_sim

# Arduino 배포용 모델 변환
python -m tirecal.export_edge

# Python-C++ 추론 일치성 검증
python deployment/check_host.py

# 전체 코드 테스트
python -m pytest -q
```


## 13. Conclusion

본 프로젝트에서는 기존에 연구한 센서 보정 및 모델 경량화 기술을 타이어 힘 추정 문제에 적용하였다.

타이어 물리 시뮬레이션을 통해 다양한 주행 및 센서 오류 환경을 구성하고, AI 센서 보정과 물리 모델을 결합하여 타이어 힘 추정 정확도를 개선하였다.

또한 실제 KIT 타이어 시험 데이터를 활용하여 물리 모델의 정합성을 개선하고, 학습하지 않은 하중 조건에서의 일반화 성능을 검증하였다.

모델의 정확도뿐만 아니라 최대오차, 모델 크기 및 추론 지연시간까지 함께 평가함으로써 제한된 하드웨어 환경에서의 활용 가능성을 고려하였다.

특히 실측 곡선 평가에서 대부분의 성능 향상이 물리 모델 최적화 과정에서 발생했다는 점을 통해, 단순히 AI 모델의 복잡도를 높이는 것보다 물리적 특성에 대한 이해와 적절한 모델 설계가 중요함을 확인하였다.


## 14. Limitations & Future Work

- 실제 차량의 IMU, 휠별 토크 및 타이어 힘이 동기화된 데이터를 활용한 가상 센서 직접 검증
- KIT 기반 가상 차량 환경에서 기존 필터보다 우수한 성능을 확보하기 위한 AI 모델 개선
- 다양한 타이어 종류, 공기압 및 노면 조건에 대한 일반화 검증
- Arduino Nano 33 BLE Sense 기반 실제 추론 지연시간, RAM 및 Flash 측정
- 횡방향 타이어 힘 및 복합 슬립 조건에 대한 추정 모델 확장


## References

- [KIT Measured Tire Dataset](https://doi.org/10.35097/p0rr2jc5wmf0drf8)
- [V1 Experimental Results](docs/RESULTS.md)
- [V2 Experimental Results](docs/RESULTS_V2.md)
- [V3 Experimental Results](docs/RESULTS_V3.md)
- [Arduino Deployment](deployment/README.md)
- [Data & License](data/README.md)

KIT 데이터 및 변환 계측점에는 CC BY-NC-SA 4.0 라이선스가 적용된다.

본 프로젝트는 독립적인 R&D 포트폴리오이며, 한국타이어의 공식 제품 또는 연구 결과물이 아니다.
