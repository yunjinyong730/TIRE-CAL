"""100 Hz 차량 로그 입력용 가상 센서 추론."""
import argparse
import csv
from pathlib import Path
import numpy as np
from .sim import WHEELS, DT, WINDOW, Config, simulate
from .evaluate import load_model, predict

INPUT = ['time_s', 'imu_ax_m_s2'] + [f'{w}_{k}' for w in WHEELS for k in (
    'omega_rad_s',
    'valid',
    'drive_Nm',
    'brake_Nm'
)]


def export_sample(path):
    r = simulate(Config(seed=42))
    data = np.column_stack([r['t'], r['imu']] + [r[key][:, i] for i in range(4) for key in ('raw', 'mask', 'drive', 'brake')])
    np.savetxt(path, data, delimiter=',', header=','.join(INPUT), comments='', fmt='%.7f')


def replay(src, dst, engine='v1'):
    # 참조 힘, 마찰계수 등 정답 열은 사용하지 않음
    with open(src, encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f)
        if not set(INPUT) <= set(rd.fieldnames or []):
            raise ValueError('CSV 입력 컬럼 확인: ' + ','.join(INPUT))
        a = np.array([[float(row[k]) for k in INPUT] for row in rd])
    if a.ndim != 2 or len(a) < WINDOW or (not np.isfinite(a).all()):
        raise ValueError('유효한 21개 이상 샘플 필요')
    if not np.allclose(np.diff(a[:, 0]), DT, rtol=0, atol=0.0001):
        raise ValueError('100 Hz 동기화 및 리샘플링 필요')
    imu = a[:, 1]
    w = a[:, 2:].reshape(-1, 4, 4)
    raw = w[:, :, 0].copy()
    mask = w[:, :, 1]
    drive = w[:, :, 2]
    brake = w[:, :, 3]
    if not np.isin(mask, [0, 1]).all() or np.any(drive < 0) or np.any(brake < 0):
        raise ValueError('valid 또는 토크 값 확인 필요')
    if not mask[0].all():
        raise ValueError('첫 샘플은 전체 휠 속도가 유효해야 함')
    for i in range(1, len(raw)):
        raw[i] = np.where(mask[i] > 0, raw[i], raw[i - 1])
    if engine == 'v2':
        from .v2 import load_edge, predict_v2
        v = predict_v2(load_edge(), dict(raw=raw, mask=mask, imu=imu, drive=drive, brake=brake))
        p = dict(omega=v['edge_omega'], alpha=v['edge_alpha'], hybrid=v['edge_int8'])
    else:
        p = predict(load_model(), raw, mask, imu, drive, brake)
    out = np.column_stack([a[WINDOW - 1:, 0]] + [p[key][:, i] for i in range(4) for key in ('omega', 'alpha', 'hybrid')])
    names = ['time_s'] + [f'{w}_{k}' for w in WHEELS for k in (
        'omega_cal_rad_s',
        'alpha_cal_rad_s2',
        'force_est_N'
    )]
    np.savetxt(dst, out, delimiter=',', header=','.join(names), comments='', fmt='%.6f')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--input')
    ap.add_argument('--output', default='prediction.csv')
    ap.add_argument('--sample')
    ap.add_argument('--engine', choices=['v1', 'v2'], default='v1')
    a = ap.parse_args()
    if a.sample:
        export_sample(a.sample)
    elif a.input:
        replay(a.input, a.output, a.engine)
    else:
        ap.error('--input 또는 --sample 필요')
