"""100Hz USB replay, 실제 보드 지연시간 및 출력 오차 기록."""
import argparse
import csv
import time
import json
from pathlib import Path
import numpy as np
import serial

P = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('--port', required=True)
p.add_argument('--out', default=str(P.parent / 'artifacts/mcu_measured.json'))
a = p.parse_args()
rows = list(csv.reader((P / 'replay_input.csv').open()))[1:]
expected = np.loadtxt(P / 'replay_expected.csv', delimiter=',', skiprows=1)
pred = []
lat = []
roundtrip = []
schedule_miss = 0
with serial.Serial(a.port, 230400, timeout=1) as s:
    time.sleep(2)
    s.reset_input_buffer()
    start = time.perf_counter()
    for i, row in enumerate(rows):
        due = start + i * 0.01
        left = due - time.perf_counter()
        if left > 0:
            time.sleep(left)
        if time.perf_counter() - due > 0.01:
            schedule_miss += 1
        t = time.perf_counter()
        s.write((str(i) + ',' + ','.join(row) + '\n').encode())
        s.flush()
        response = s.readline().decode().strip().split(',')
        roundtrip.append((time.perf_counter() - t) * 1000)
        if not response or response[0] != str(i):
            raise RuntimeError(f'응답 누락: {i}, {response}')
        if i < 20:
            if response[1:] != ['WARMUP']:
                raise RuntimeError('warmup 오류')
            continue
        if len(response) != 6:
            raise RuntimeError(f'응답 오류: {response}')
        pred.append([float(v) for v in response[1:5]])
        lat.append(float(response[5]) / 1000)
err = np.abs(np.array(pred) - expected)
result = dict(
    source='physical board serial replay',
    samples=len(lat),
    kernel_mean_ms=float(np.mean(lat)),
    kernel_p99_ms=float(np.quantile(lat, 0.99)),
    kernel_max_ms=float(max(lat)),
    kernel_deadline_misses=int(np.sum(np.array(lat) > 10)),
    host_schedule_misses=schedule_miss,
    roundtrip_p99_ms=float(np.quantile(roundtrip, 0.99)),
    force_max_abs_N=float(err.max()),
    force_rmse_N=float(np.sqrt(np.mean(err ** 2)))
)
Path(a.out).write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
