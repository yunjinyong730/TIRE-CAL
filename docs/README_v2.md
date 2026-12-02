# TIRE-CAL v2.0 | Robust & Embedded Virtual Tire Sensor

**타이어 물리 시뮬레이션과 AI 센서 보정을 결합해, 차량 센서 및 휠별 토크 신호만으로 타이어 종방향 힘을 추정하는 가상 센서.**

독립 R&D 포트폴리오 · 실차 미검증 PoC · 한국타이어 공식 제품 아님.

![Virtual test](docs/v2-dashboard.png)

## Quick start (macOS / Linux)

Python 3.10~3.13 (설치 가능한 PyTorch 버전) 권장.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

브라우저에서 http://127.0.0.1:8000 접속. Windows PowerShell은 `.venv\Scripts\Activate.ps1` 사용. v1/v2 모델과 결과 파일 포함, 재학습 불필요. 기본 엔진은 v2 INT8 가중치 모델. v1 엔진 선택 가능.

## v2 추가 기능

| 기능 | 구현 |
|---|---|
| Measured data | 공개 논문 실제 종방향 시험 곡선의 마커 33개 수동 판독, 22개 파라미터 적합 / 11개 보류 평가 |
| OOD robustness | 110회 학습, 25회 검증, 기존 시험 24회 및 새로운 Brush OOD 12회 비교 |
| Embedded | PyTorch 278→24→16→3 MLP, INT8 가중치/FP32 활성화, 고정 버퍼 C++ 추론 |
| Dashboard | Virtual test 엔진 선택, OOD·Measured·Edge 탭, Dark/Light 테마 |
| Reproducibility | 학습 모델, 지표 JSON, 원본 계측 CSV 입력 스키마, 11개 테스트, C++ host parity |

![OOD](docs/v2-ood.png)
![Measured](docs/v2-measured.png)
![Edge](docs/v2-edge.png)

## Results

| 평가 | v1 / 기준 | v2 / 개선 |
|---|---:|---:|
| 기존 가상 시험 24회 RMSE (N) | 45.19 | 47.64 |
| 기존 OOD 6회 RMSE (N) | 68.29 | 71.06 |
| 신규 OOD 12회 RMSE (N) | 123.23 | 108.69 |
| 신규 OOD 최대 절대오차 (N) | 2665.19 | 797.03 |
| 실측 곡선 보류점 RMSE (N) | 304.59 (D만 적합) | 155.29 (BCDE 적합) |
| 파라미터 | 29,539 | 7,147 |
| 학습 배열 크기 | 118,156 B (v1 FP32 파라미터) | 7,448 B (v2 INT8 W + FP32 scale/bias) |

v2는 모든 조건에서 v1보다 정확하지 않다. 신규 저마찰 시험의 개선이 전체 신규 OOD RMSE를 주로 개선했으며 기존 OOD 및 신규 split μ는 악화됐다. 최대오차는 크게 줄었지만 P95가 반드시 개선되는 것은 아니다. 자세한 수치와 제약은 [docs/RESULTS_V2.md](docs/RESULTS_V2.md).

## 학습 및 재현

```bash
python -m tirecal.v2
python -m tirecal.benchmark_v2
python -m tirecal.measured
python -m tirecal.export_edge
python deployment/check_host.py
python -m pytest -q
```

`model.pt`와 `model_v1.pt`는 v1 비교용, `edge.pt`는 v2. `benchmark_v2.json`에 RMSE, MAE, P95, 최대오차와 시나리오별 지표를 저장. CPU P99는 측정 환경마다 다름. 기존 v1 재학습 코드와 지표도 보존 (`docs/README_v1.md`). v1 재학습 결과를 v2 비교 기준으로 쓰려면 새 `model.pt`를 `model_v1.pt`에 복사 후 평가.

## 차량 로그 추론

```bash
python -m tirecal.replay --sample artifacts/sample_input.csv
python -m tirecal.replay --input artifacts/sample_input.csv --output prediction.csv --engine v2
```

예제는 가상 데이터. 100 Hz 동기 입력, FL/FR/RL/RR 순서의 휠 각속도(rad/s), 유효 mask, IMU 종가속도(m/s²), 휠별 구동/제동 토크(N·m, 제동 크기 양수). 추론에 μ, Fz, 실제 속도, 기준 힘을 전달하지 않음. 토크를 확보할 수 있는 4륜 독립 구동 EV를 가정. 일반 OBD-II로 휠별 토크를 얻을 수 있다고 가정하지 않음.

## 실측 데이터 검증

[데이터 출처와 스키마](data/README.md) 참고. 기본 곡선 검증은 Salehi et al. (2021) Fig.18의 실제 계측 마커 판독값이며 원시 계측 파일이나 독립 타이어 시험이 아니다. 해당 곡선 파라미터는 별도 검증에만 사용하며 v2 학습 데이터 또는 차량 추론 파라미터에 자동 반영하지 않는다.

```bash
python -m tirecal.measured --curve data/salehi_fig18_digitized.csv
python -m tirecal.measured --curve my_curve.csv --out my_curve_metrics.json
python -m tirecal.measured --vehicle synchronized_vehicle.csv --out vehicle_metrics.json
```

KIT 원시 데이터의 다운로드가 작업 환경에서 불가했으므로 KIT 실험 결과는 없음. 실제 차량 검증용 CSV는 동기화된 기준 힘이 반드시 필요하다. 원본 KIT 파일 구조에 맞춘 전용 변환기는 구현하지 않았고 표준 CSV로 변환 후 사용한다.

## Arduino Nano 33 BLE Sense

[배포 및 실측 절차](deployment/README.md). 21-frame ring buffer, 정적 배열, 4륜 공용 모델. 네이티브 C++ 호스트에서 1,120개 출력 검증 완료. 실제 보드 컴파일·업로드·Flash/RAM·지연시간은 미검증. 완전 정수 INT8이나 TFLite Micro가 아닌 INT8 가중치/FP32 활성화 커널이다.

## 안전성 및 한계

현재 모델은 직진, 독립 휠 토크 신호를 제공하는 EV에 대한 연구 PoC. 노면 마찰 한계 추정, 요 운동, 선회, ABS/ESC 제어, 실제 차량 안전 기능으로 검증되지 않았다. 미확인 토크 및 유효 반경 변화는 식별 한계가 존재한다. 시뮬레이션과 실차 사이의 도메인 격차를 완전히 해결한 것이 아니다. 대시보드는 독립 포트폴리오로 한국타이어 공식 로고는 사용하지 않았다.

## Structure

```
tirecal/          v1 modules, v2, benchmark_v2, measured, export_edge
web/              7-tab engineering dashboard
artifacts/        v1/v2 weights, evaluation, measured curve, host parity
 data/            published curve digitization and source notes
 deployment/      Arduino sketch, native C++ validation, USB replay
 tests/           automated tests
 docs/            results, screenshots, v1 history
```
