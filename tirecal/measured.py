"""실측 곡선 검증 및 외부 시험 CSV 평가."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .evaluate import ROOT, metrics


def magic(s, b, c, d, e):
    z = b * s
    return d * np.sin(c * np.arctan(z - e * (z - np.arctan(z))))


def validate_curve(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    s = np.array([float(r['slip_abs']) for r in rows])
    f = np.array([float(r['force_abs_N']) for r in rows])
    fit = np.array([r['group'] == 'fit' for r in rows])
    test = np.array([r['group'] == 'test' for r in rows])
    if not np.all(fit | test) or fit.sum() < 5 or test.sum() < 3 or (not np.all(np.isfinite(s) & np.isfinite(f))) or np.any(s < 0) or np.any(f < 0):
        raise ValueError('입력 및 fit/test 그룹 확인')
    # 기준 모델은 크기 계수만 적합, 최적화 모델은 형상도 적합
    p = least_squares(
        lambda q: magic(s[fit], 12, 1.75, q[0], 0.72) - f[fit],
        [max(f[fit])],
        bounds=([1], [50000])
    ).x
    q = least_squares(
        lambda q: magic(s[fit], *q) - f[fit],
        [18, 1.8, max(f[fit]), 0.5],
        bounds=([1, 1, 1, -1], [150, 2.5, 50000, 1]),
        max_nfev=3000
    ).x
    base = magic(s, 12, 1.75, p[0], 0.72)
    pred = magic(s, *q)
    return dict(
        source='published measurement markers; manually digitized; approximate' if Path(path).name == 'salehi_fig18_digitized.csv' else 'user supplied curve CSV; provenance must be verified',
        source_url='https://ris.utwente.nl/ws/portalfiles/portal/267880840/Salehi_2021_Understanding_test_modalities_of_ti.pdf#page=14' if Path(path).name == 'salehi_fig18_digitized.csv' else None,
        fit_points=int(fit.sum()),
        test_points=int(test.sum()),
        metrics={'baseline': metrics(base[test], f[test]), 'fitted': metrics(pred[test], f[test])},
        parameters=dict(zip('BCDE', map(float, q))),
        points=[
            dict(
                slip=float(a),
                force=float(b),
                group=r['group'],
                baseline=float(c),
                fitted=float(d)
            ) for a,
            b,
            c,
            d,
            r in zip(s, f, base, pred, rows)
        ],
        scope='동일 곡선 내 보류점 보간 검증; 실차 가상 센서 또는 독립 타이어 검증 아님'
    )


def validate_vehicle(path):
    # 동기화된 실제 휠속도/토크/IMU/힘 기준값이 있을 때만 평가
    from .v2 import load_edge, predict_v2
    from .evaluate import predict, load_model
    from .sim import WINDOW, DT, WHEELS
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    t = np.array([float(r['t']) for r in rows])
    if len(t) < WINDOW or not np.allclose(np.diff(t), DT, atol=0.0001):
        raise ValueError('100 Hz 동기화 데이터 필요')

    def col(k):
        return np.array([float(r[k]) for r in rows])

    def four(k):
        return np.column_stack([col(f'{k}_{w}') for w in WHEELS])
    r = dict(
        raw=four('omega'),
        mask=four('mask'),
        drive=four('drive'),
        brake=four('brake'),
        imu=col('imu')
    )
    if not np.isin(r['mask'], [0, 1]).all() or not r['mask'][0].all() or np.any(r['drive'] < 0) or np.any(r['brake'] < 0):
        raise ValueError('mask 또는 토크 확인')
    for i in range(1, len(t)):
        r['raw'][i] = np.where(r['mask'][i] > 0, r['raw'][i], r['raw'][i - 1])
    ref = four('force_ref')[WINDOW - 1:]
    if not np.isfinite(ref).all():
        raise ValueError('기준 힘 NaN/Inf 불가')
    a = predict(load_model(), **r)
    b = predict_v2(load_edge(), r)
    return dict(
        source='user supplied synchronized vehicle reference; provenance must be verified',
        samples=ref.size,
        metrics={
            k: metrics(v, ref) for k,
            v in {
                **{k: a[k] for k in ['raw', 'filter', 'hybrid']},
                'edge_int8': b['edge_int8']
            }.items()
        }
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--curve', default=str(ROOT / 'data/salehi_fig18_digitized.csv'))
    p.add_argument('--vehicle')
    p.add_argument('--out', default=str(ROOT / 'artifacts/measured.json'))
    a = p.parse_args()
    r = validate_vehicle(a.vehicle) if a.vehicle else validate_curve(a.curve)
    Path(a.out).write_text(json.dumps(r, indent=2, ensure_ascii=False))
    print(json.dumps(r['metrics'], indent=2))
