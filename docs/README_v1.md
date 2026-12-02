# TIRE-CAL | Virtual Tire Lab

**타이어 물리 시뮬레이션과 AI 센서 보정을 결합해, 차량 센서 및 휠별 토크 신호만으로 타이어 종방향 힘을 추정하는 가상 센서.**

독립 포트폴리오 연구 프로젝트 · 실차 미검증 PoC. 한국타이어 공식 제품/프로그램이 아님.

![Dashboard](docs/dashboard.png)

## Quick start

Python 3.10~3.13 (PyTorch 지원 버전) 권장. 압축 해제 후 `TIRE-CAL` 폴더에서 실행.

```bash
python -m venv .venv
source .venv/bin/activate       # macOS / Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

브라우저에서 `http://127.0.0.1:8000` 접속. 모델 및 평가 결과 포함, 재학습 없이 실행 가능. 포트 충돌 시 `python -m uvicorn app:app --port 8001`.

## Dashboard

- Virtual test: 속도·하중(차량 질량)·노면·센서 오류·시나리오·타이어 모델 설정, 4륜 힘 Replay, 휠별 그래프와 기준 모델 비교, CSV 추출.
- Model validation: 24회 독립 시험 및 OOD, 센서 오차, 학습 곡선.
- Runtime profile: CPU 모델/전체 추론의 지연시간, 파라미터, 체크포인트 크기.
- System design: 실차 입력 및 적용 범위. Dark/Light 전환.

## Method

1. 직진 4륜 독립 토크 EV의 종방향 동역학 모델 구현. Magic Formula / Brush, 하중 이동, tire force relaxation, 회전 관성·반경·손실·토크 오차 변화.
2. 100 Hz 센서 신호에 노이즈·bias·scale·drift·dropout 적용.
3. 과거 21개 샘플의 끝점 2차 회귀 + MLP로 각속도/각가속도 보정.
4. `Fx = (Tdrive - Tbrake - J*alpha - Tloss)/R`로 힘 추정. 물리식 잔차는 작은 MLP로 보완.
5. 시뮬레이터의 실제 μ, Fz, 차량 속도, Fx는 학습 타깃 또는 평가/시각화용이며 모델 입력에 사용하지 않음.

모델 입력: FL/FR/RL/RR 각속도(rad/s), 유효 mask, IMU 종가속도(m/s²), 휠별 구동/제동 토크(N·m). 각 휠에 동일 가중치 모델 적용. 21×13 + 5개 파생 특성. 전체 29,539 파라미터. 100 Hz 동기 입력 가정.

## Reproduce

```bash
python -m tirecal.train --epochs 10 --train-runs 45
python -m tirecal.evaluate
python -m pytest -q
```

학습 결과 및 지표는 `artifacts/`에 저장. 자세한 결과와 실패 조건은 [docs/RESULTS.md](docs/RESULTS.md) 참고.

## Vehicle log interface

시뮬레이터 없이 100 Hz 동기화된 CSV만으로 추론 가능. 예제 CSV는 가상 데이터임.

```bash
python -m tirecal.replay --sample artifacts/sample_input.csv
python -m tirecal.replay --input artifacts/sample_input.csv --output prediction.csv
```

입력: `time_s,imu_ax_m_s2` 및 각 휠 `FL_omega_rad_s,FL_valid,FL_drive_Nm,FL_brake_Nm` 등 (FR/RL/RR 동일). 누락값은 유효 mask=0, 숫자 placeholder 필요. 최초 유효 샘플부터 21개 확보 후 출력. 제동 토크는 양의 크기. 외부 데이터의 실제 센서 보정 정확도는 별도 기준 계측 필요.

```python
from tirecal.stream import VirtualSensor
sensor = VirtualSensor()
# 100 Hz, FL/FR/RL/RR 순서
result = sensor.update([68,68,68,68], [1,1,1,1], 0.3,
                       [100,100,100,100], [0,0,0,0])
# 21개 샘플 이전에는 None. 이후 omega/alpha/force_N/valid_fraction 반환.
```

`valid_fraction`은 이력 내 수신 비율이며 통계적 신뢰구간이 아님. 로그의 시각/통신·토크 변환은 차량별 adapter에서 처리해야 함.

## Results & limitations

24회 가상 시험에서 힘 RMSE Raw 131.48 N → Hybrid 45.19 N (65.63% 감소). 강한 인과 다항 필터 45.82 N 대비 1.38% 감소. Split μ / OOD 및 일부 꼬리 오차는 오히려 악화. 데이터가 시뮬레이션뿐이므로 실제 차량에 적용 가능성을 검토한 PoC 수준.

차량별 휠 토크와 파라미터 접근이 필요하다. 일반 OBD-II에서 휠별 토크가 제공된다는 가정은 하지 않는다. 실제 접촉 종방향 힘을 추정하며 최대 가용 마찰력/ABS 제어용 제품이 아니다. 직진 모델이므로 split μ의 요 운동, 선회, 횡방향 힘은 해석하지 않는다. 저속/휠 잠김은 정밀 검증 대상이 아니다. FEA, Project Chrono, 실측 KIT 데이터 검증, MCU 양자화·배포는 미포함.

## References

- Hankook Tire, Brand Identity (orange / black): https://www.hankooktire.com/global/en/company/brand-identity.html — 색상 참고, 공식 로고 미사용.
- Modular scheme for four-wheel-drive electric vehicle tire-road force and velocity estimation, https://doi.org/10.1049/iet-its.2018.5098
- Estimation of Longitudinal Force and Sideslip Angle for Intelligent Four-Wheel Independent Drive Electric Vehicles, https://doi.org/10.3390/s18041268
- KIT tire force transmission dataset (후속 실측 검증 후보, 미사용): https://doi.org/10.35097/p0rr2jc5wmf0drf8

## Structure

```
tirecal/     sim, features, model, train, evaluate, replay, stream
web/         dashboard HTML/CSS/JS
artifacts/   checkpoint, training, benchmark, sample CSV
 tests/      물리 모델, 인과성, 추론, 스트리밍, CSV 검증
 docs/       결과 및 스크린샷
app.py       FastAPI endpoints
run.py       local dashboard runner
```
