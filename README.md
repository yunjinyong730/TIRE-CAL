# TIRE-CAL
### Physics-Guided AI Virtual Tire Sensor

타이어 물리 시뮬레이션과 AI 기반 센서 보정을 결합하여, 차량 센서 및 휠별 토크 정보로부터 타이어 종방향 힘을 추정하는 가상 센서 시스템

`Python` `PyTorch` `SciPy` `NumPy` `C++` `Arduino` `FastAPI`

![Virtual Test Bench](docs/screenshots/virtual-test.png)

## 1. Background

타이어에 작용하는 힘은 차량의 가속, 제동 및 주행 안정성에 영향을 미치는 주요 변수지만, 실제 차량에서 이를 직접 측정하기 위해서는 별도의 계측 장비가 필요하다.

또한 기존 차량 센서를 활용하여 타이어 힘을 추정하는 과정에서 센서의 Noise, Bias, Drift 등이 예측 정확도를 저하시킬 수 있다.

이에 기존 연구에서 수행했던 센서 보정 및 모델 경량화 기술을 타이어 도메인에 적용하고자 하였다.

- 타이어 물리 모델 기반 가상 차량 시험 환경 구축
- AI 기반 차량 센서 보정 및 타이어 힘 추정
- 실제 타이어 시험 데이터 기반 물리 모델 정합성 검증
- 제한된 하드웨어 환경을 고려한 모델 경량화


## 2. System Architecture

```mermaid
flowchart TD
    A["Virtual Tire Simulation<br/>Magic Formula / Brush / KIT"]
    B["Vehicle Sensor Data<br/>Wheel Speed / IMU / Torque"]
    C["Sensor Error Injection<br/>Noise / Bias / Drift / Dropout"]
    D["AI Sensor Calibration<br/>Lightweight Temporal MLP"]
    E["Wheel Dynamics"]
    F["Residual Learning"]
    G["Virtual Tire Force Sensor<br/>FL / FR / RL / RR"]
    H["Dashboard / Edge Deployment"]
    I["KIT Measured Data"]
    J["Physical Model Parameter Fitting"]

    I --> J --> A
    A --> B --> C --> D
    D --> E
    D --> F
    E --> G
    F --> G
    G --> H

    style D fill:#f47726,color:#111
    style F fill:#f47726,color:#111
    style G fill:#f47726,color:#111
```

타이어 물리 시뮬레이션을 통해 다양한 주행 조건과 센서 오류 환경을 구성하였다.

이후 센서 보정 모델을 통해 휠 각속도 및 각가속도를 보정하고, Wheel Dynamics와 Residual Learning을 결합하여 타이어 종방향 힘을 추정하도록 설계하였다.

추론 과정에서는 실제 차량에서 직접 확보하기 어려운 노면 마찰계수, 수직 하중 및 타이어 힘 정답을 입력으로 사용하지 않는다.


## 3. Key Results

| 평가 항목 | 기존 | 개선 | 개선율 |
|:---|---:|---:|---:|
| 타이어 힘 RMSE (가상 시험) | 131.48 N | 45.19 N | **65.6%** |
| 휠 각가속도 RMSE | 31.28 rad/s² | 6.35 rad/s² | **79.7%** |
| 신규 OOD 힘 RMSE (V1 → V2) | 123.23 N | 108.69 N | **11.8%** |
| 신규 OOD 최대오차 (V1 → V2) | 2,665.19 N | 797.03 N | **70.1%** |
| KIT 실측 곡선 RMSE | 873.54 N | 121.74 N | **86.1%** |
| KIT 미학습 하중 RMSE | 873.54 N | 147.19 N | **83.2%** |
| 모델 파라미터 | 29,539 | 7,147 | **75.8%** |
| 가중치 관련 배열 크기 | 115.39 KiB | 7.27 KiB | **93.7%** |

※ 차량용 가상 센서와 KIT 실측 곡선 모델은 별도의 평가 결과이며, 각각 가상 시험과 실제 타이어 특성 곡선을 대상으로 한다.


## 4. Virtual Tire Simulation

Magic Formula 및 Brush Model 기반의 4륜 차량 동역학 시뮬레이터를 구현하였다.

- 100 Hz 기반 차량 센서 데이터 생성
- 가속, 제동, 노면 변화 및 하중 이동 시뮬레이션
- Noise, Bias, Drift, Scale Error 및 센서 결측 모사
- 4개 휠별 종방향 힘 실시간 추정
- 센서 보정 전후 및 비교 모델별 성능 분석

실제 KIT 시험 데이터로부터 식별한 타이어 물리 모델도 시뮬레이터에 적용하여 평가할 수 있도록 구성하였다.


## 5. AI Sensor Calibration & Force Estimation

![Model Validation](docs/screenshots/model-validation.png)

휠 속도를 미분하여 각가속도를 계산하는 과정에서 센서 노이즈가 증폭되고, 이는 최종 타이어 힘 추정 오차로 이어진다.

이를 해결하기 위해 경량 시계열 MLP 기반 센서 보정 모델을 구현하였다.

보정된 각가속도를 Wheel Dynamics에 적용하고, 물리 모델에서 발생하는 잔차를 AI로 추가 보정하였다.

### Performance

24회의 독립 가상 시험을 기반으로 성능을 평가하였다.

| Model | RMSE (N) |
|:---|---:|
| Raw Dynamics | 131.48 |
| Causal Filter + Dynamics | 45.82 |
| AI Calibration + Dynamics | 45.36 |
| **TIRE-CAL V1** | **45.19** |

센서 보정을 통해 Raw Dynamics 대비 타이어 힘 RMSE를 65.6% 감소시켰다. Causal Filter 대비 개선율은 1.4%이며, 8개 평가 시나리오 중 7개에서 더 낮은 RMSE를 확인하였다.


## 6. OOD Robustness

![OOD Robustness](docs/screenshots/ood-robustness.png)

특정 차량 및 센서 환경에 대한 과적합을 줄이기 위해 Domain Randomization을 적용하였다.

학습 과정에서 차량 질량, 타이어 물리 파라미터, 주행 속도, 노면 마찰계수 및 센서 오류를 다양하게 변경하였다.

| Model | 신규 OOD RMSE (N) |
|:---|---:|
| Raw Dynamics | 250.76 |
| Causal Filter | 128.26 |
| TIRE-CAL V1 | 123.23 |
| **TIRE-CAL V2 (FP32)** | **105.98** |
| TIRE-CAL V2 (INT8 Weight) | 108.69 |

경량화된 V2 양자화 모델에서도 V1 대비 신규 OOD 환경의 RMSE를 11.8%, 최대오차를 70.1% 감소시켰다.

다만 기존 OOD 조건에서는 약 4%의 성능 저하가 발생하여, 모델 경량화와 조건별 일반화 성능 사이의 Trade-off를 확인하였다.


## 7. KIT Measured Data Validation

![KIT Measured Data](docs/screenshots/kit-measured.png)

시뮬레이션 환경에서만 성능을 평가하는 한계를 보완하기 위해 KIT(Karlsruhe Institute of Technology)의 실제 타이어 시험 데이터를 활용하였다.

### Dataset

| 항목 | 내용 |
|:---|:---|
| Test Bench | KIT Inner Drum Test Bench |
| Tire | 205/55 R17 Summer Tire |
| Road Surface | Dry Asphalt |
| Inflation Pressure | 2.4 bar |
| Vertical Load | 1,250 / 4,000 / 6,000 N |
| Test Runs | 종방향 시험 12회 |
| Measurement Points | 365개 |
| Format | TYDEX |

TYDEX 데이터 파서를 구현하고 좌표계 중복 제거 및 채널별 Scaling Factor를 적용하였다.

### Physical Model Calibration & Sim-to-Real

기존 Magic Formula에 하중 의존성을 추가하고, 실제 시험 데이터를 기반으로 물리 모델 파라미터를 최적화하였다.

또한 시뮬레이션 데이터로 사전학습한 별도의 타이어 특성 곡선 MLP를 실제 시험 데이터로 Fine-tuning하고, 물리 모델과 Residual Learning을 결합한 Hybrid Model을 평가하였다.

![KIT Validation Results](docs/screenshots/kit-validation.png)

| Model | Repeat Test RMSE (N) | Load OOD RMSE (N) |
|:---|---:|---:|
| Nominal Physics | 873.54 | 873.54 |
| Scale-only Fit | 355.47 | 357.77 |
| Load-aware Physics | 126.41 | 150.01 |
| Simulation-only AI | 880.86 | 880.86 |
| Fine-tuned AI | 134.57 | 204.77 |
| **Hybrid Curve AI** | **121.74** | **147.19** |

동일 시험의 데이터가 학습 및 평가에 동시에 포함되지 않도록 시험 회차 단위로 분리하였다. 추가로 특정 하중의 데이터를 모두 제외한 Leave-One-Load-Out 평가를 수행하였다.

- 기존 물리 모델 대비 반복 시험 RMSE **86.1% 감소**
- 기존 물리 모델 대비 미학습 하중 RMSE **83.2% 감소**
- Simulation-only AI 대비 Fine-tuning 후 반복 시험 RMSE **84.7% 감소**

대부분의 성능 향상은 물리 모델 파라미터 최적화에서 발생하였다. 최적화된 물리 모델 대비 Residual Learning의 추가 개선율은 반복 시험 3.7%, 미학습 하중 1.9%이다.

Dataset: [KIT Tire Force Transmission Characteristics](https://doi.org/10.35097/p0rr2jc5wmf0drf8)


## 8. Edge AI Optimization

![Edge Deployment](docs/screenshots/edge-deployment.png)

Arduino Nano 33 BLE Sense 환경에서의 추론을 고려하여 센서 보정 및 잔차 예측 모델을 하나의 경량 MLP로 통합하였다.

- 경량 MLP 구조: 278 → 24 → 16 → 3
- Channel-wise INT8 Weight Quantization
- 4개 휠 간 모델 가중치 공유
- Ring Buffer 및 정적 메모리 할당
- Native C++ 추론 엔진 구현

| Metric | V1 | V2 |
|:---|---:|---:|
| Parameters | 29,539 | **7,147** |
| Learned Arrays | 115.39 KiB | **7.27 KiB** |
| Weight Precision | FP32 | INT8 |
| Activation Precision | FP32 | FP32 |

Python과 C++ 추론 결과 1,120개를 비교하여 최대 출력 차이가 0.00147 N임을 확인하였다.

Arduino 배포용 펌웨어 및 USB Serial 기반 성능 측정 코드를 구현하였다.


## 9. Runtime Profile

![Runtime Profile](docs/screenshots/runtime-profile.png)

100 Hz 환경에서의 실시간 추론 가능성을 확인하기 위해 CPU 1 Thread 환경에서 4개 휠에 대한 V1 추론 성능을 300회 측정하였다.

| Metric | Model Only | Feature + Model |
|:---|---:|---:|
| Mean Latency | 0.100 ms | 0.427 ms |
| P99 Latency | 0.221 ms | 0.756 ms |
| Max Latency | 0.262 ms | 1.556 ms |
| Deadline Miss (10 ms) | 0 | 0 |

전처리 및 모델 추론을 포함한 전체 과정에서 10 ms 처리 주기를 만족하였다.


## 10. Project Structure

```text
TIRE-CAL/
├── tirecal/       # 시뮬레이션, 모델 학습 및 평가
├── deployment/    # Arduino 배포 및 C++ 추론
├── artifacts/     # 학습 모델 및 실험 결과
├── data/          # KIT 데이터 및 전처리 정보
├── web/           # 엔지니어링 대시보드
├── tests/         # 시스템 및 모델 검증
├── docs/          # 실험 결과 및 기술 문서
├── app.py
├── run.py
└── requirements.txt
```


## 11. Getting Started

Python 3.9–3.12 권장

```bash
git clone https://github.com/yunjinyong730/TIRE-CAL.git
cd TIRE-CAL

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python run.py
```

http://127.0.0.1:8000

학습된 모델과 평가 결과가 포함되어 있어 별도의 학습 없이 실행 가능하다.

### Reproducibility

```bash
# KIT 데이터 분석 및 모델 학습
python -m tirecal.kit

# KIT 기반 가상 차량 시험
python -m tirecal.kit_sim

# Python-C++ 추론 일치성 검증
python deployment/check_host.py

# 전체 테스트
python -m pytest -q
```


## 12. Limitations & Future Work

- KIT 데이터는 시험 후 보정 및 군집화된 특성 곡선으로, 시간 동기화된 실차 센서 및 토크 데이터는 포함하지 않는다.
- KIT 실측 곡선 검증과 차량용 가상 센서 검증은 독립적으로 수행하였다.
- KIT 기반 가상 차량 시험에서는 Causal Filter가 기존 AI 모델보다 우수하여 추가적인 모델 개선이 필요하다.
- Arduino 배포 코드 및 C++ 연산 일치성 검증은 완료하였으며, 실제 MCU의 Latency, RAM 및 Flash 측정은 향후 수행 예정이다.


## References

- [KIT Measured Tire Dataset](https://doi.org/10.35097/p0rr2jc5wmf0drf8)
- [V1 Experimental Results](docs/RESULTS.md)
- [V2 Experimental Results](docs/RESULTS_V2.md)
- [V3 Experimental Results](docs/RESULTS_V3.md)
- [Arduino Deployment](deployment/README.md)
- [Data & License](data/README.md)

KIT 데이터 및 변환 계측점에는 CC BY-NC-SA 4.0 라이선스가 적용된다.
