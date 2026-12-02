# TIRE-CAL v3.0 | KIT Measured Data & Sim-to-Real Validation

**타이어 물리 시뮬레이션과 경량 AI 센서 보정을 결합하여 차량 센서 및 휠별 토크 기반의 타이어 종방향 힘을 추정하는 가상 센서 시스템.**

독립 R&D 포트폴리오 · 한국타이어 공식 제품 아님 · 실차 및 실제 MCU 미검증.

![KIT measured validation](docs/v3-kit.png)

## Mac 실행

Python 3.9–3.12 권장 (3.13 이상은 새 PyTorch 호환 환경 필요). 압축을 바탕화면에 푼 경우:

```bash
cd ~/Desktop/TIRE-CAL-v3
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py
```

http://127.0.0.1:8000 접속. 기존 v2 서버는 먼저 Control+C로 종료. 기존 v1/v2 학습 모델과 KIT 평가 결과 포함, 재학습 불필요. 기존 v2 가상환경을 복사하지 않는 것을 권장. `run.py`는 서버 실행 전 NumPy–PyTorch 연동을 확인하며 API 실패 시 실제 오류를 표시.

## V3 변경 사항

- 사용자가 제공한 KIT 공식 배포 TAR/ZIP 파싱, TYDEX W 채널 배율 반영, 12회 종방향 시험 / 365점 분석
- 반복 회차 보류 및 하중 전체 보류의 2개 검증 프로토콜, 6가지 비교 모델
- 실제 곡선 기반 하중 의존형 Magic Formula 파라미터 적합 및 PyTorch 잔차 학습
- 기존 가상 곡선으로 사전학습한 별도 MLP의 KIT fine-tuning 검증
- Virtual Test의 `KIT · fitted dry-asphalt curve` 옵션 및 6회 신규 가상 차량 시험
- KIT Measured Data에서 평가 split / 시험 회차 선택, 계측점 및 예측 비교, JSON/CSV 다운로드
- V2 OOD, Arduino 펌웨어, Dark/Light 테마 유지

| RMSE (N) | Nominal | Fitted physics | Hybrid curve |
|---|---:|---:|---:|
| 반복 회차 보류 | 873.54 | 126.41 | 121.74 |
| 하중 전체 보류 | 873.54 | 150.01 | 147.19 |

실측 데이터는 보정·군집화된 시험 특성 곡선이며 실차 IMU, 휠별 토크, 타임스탬프가 없다. 별도 curve 모델 평가이지 v2 차량 AI의 실차 검증은 아니다. KIT 기반 가상 차량 시험에서는 기존 필터가 가장 우수했다. 전체 비교와 한계는 [RESULTS_V3.md](docs/RESULTS_V3.md).

## Reproducibility

```bash
python -m tirecal.kit
python -m tirecal.kit_sim
python -m pytest -q
```

결과: `artifacts/kit_v3.json`, `artifacts/kit_predictions.csv`, `artifacts/kit_sim.json`. KIT 배포 원본과 라이선스 안내는 [data/README.md](data/README.md). 데이터 및 변환 계측점은 CC BY-NC-SA 4.0으로 배포/사용 조건 확인.

## Existing V2 functionality

Arduino Nano 33 BLE Sense 배포 및 v2 재학습: [deployment/README.md](deployment/README.md), [docs/README_v2.md](docs/README_v2.md), [docs/RESULTS_V2.md](docs/RESULTS_V2.md). 실제 Arduino 지연시간은 측정하지 않았으며 v3에서 기존 차량용 모델을 재학습하지 않았다. KIT curve MLP는 별도 실측 곡선 비교 모델이고 Arduino 펌웨어에는 포함되지 않음.
