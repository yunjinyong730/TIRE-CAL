"""학습 가중치, 회귀 계수 및 MCU 검증 벡터 생성."""
import csv
import json
import numpy as np
from .v2 import load_edge, QuantEdge, predict_v2
from .features import _poly, features
from .sim import Config, simulate, WINDOW
from .evaluate import ROOT


def floats(a):
    return ','.join((f'{float(v):.9e}f' for v in a.ravel()))


def export():
    out = ROOT / 'deployment/arduino/TireCal'
    out.mkdir(parents=True, exist_ok=True)
    q = QuantEdge(load_edge())
    s = '#pragma once\n#include <stdint.h>\n// 학습 가중치 및 회귀 계수\n'
    for i, (w, scale, bias) in enumerate(q.layers):
        s += f'static const int8_t W{i}[{w.size}] = {{' + ','.join((str(int(v)) for v in w.ravel())) + '};\n'
        for name, a in [('S', scale), ('B', bias)]:
            s += f'static const float {name}{i}[{a.size}] = {{' + floats(a) + '};\n'
    for i, p in enumerate(_poly[:2]):
        s += f'static const float P{i}[21] = {{' + floats(p) + '};\n'
    (out / 'weights.h').write_text(s)
    r = simulate(Config(
        seed=8111,
        seconds=3,
        scenario='split_mu',
        fault='severe',
        tire='brush',
        variation=2.0
    ))
    x, b = features(r['raw'], r['mask'], r['imu'], r['drive'], r['brake'])
    _, _, force = q(x, b)
    # MCU와 PC의 동일 입력 및 출력 비교
    frame = np.column_stack([r['raw'], r['mask'], r['drive'], r['brake'], r['imu']])
    np.savetxt(
        ROOT / 'deployment/replay_input.csv',
        frame,
        delimiter=',',
        fmt='%.9g',
        header=','.join([f'{k}_{w}' for k in ['omega', 'mask', 'drive', 'brake'] for w in ['FL', 'FR', 'RL', 'RR']] + ['imu']),
        comments=''
    )
    np.savetxt(
        ROOT / 'deployment/replay_expected.csv',
        force,
        delimiter=',',
        fmt='%.9g',
        header='FL,FR,RL,RR',
        comments=''
    )
    print('exported', out)


if __name__ == '__main__':
    export()
