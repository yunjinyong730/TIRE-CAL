"""KIT TYDEX 계측 곡선 파싱 및 시험 단위 평가."""
import argparse
import csv
import io
import json
import re
import tarfile
import zipfile
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.optimize import least_squares
from .evaluate import ROOT, metrics

SOURCE = 'https://doi.org/10.35097/p0rr2jc5wmf0drf8'
DEFAULT = ROOT / 'data/kit/10.35097-p0rr2jc5wmf0drf8.tar'
KEYS = ('nominal', 'scale_fit', 'physics', 'sim_ai', 'transfer_ai', 'hybrid')


def parse_tydex(raw):
    # 채널 정의의 배율을 그대로 적용
    text = raw.decode('latin1')
    section = ''
    names = []
    scales = []
    data = []
    constants = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('**'):
            section = line[2:].strip()
            continue
        if not line or line.startswith('!'):
            continue
        p = line.split()
        if section == 'MEASURCHANNELS':
            names.append(p[0])
            scales.append(float(p[-1]))
        elif section == 'CONSTANTS':
            constants[p[0]] = p[-1]
        elif section == 'MEASURDATA':
            try:
                row = [float(x) for x in p]
            except ValueError:
                raise ValueError('TYDEX 수치 형식 확인')
            if len(row) != len(names):
                raise ValueError('TYDEX 채널 수 불일치')
            data.append(row)
    a = np.asarray(data) * np.asarray(scales)
    if not np.isfinite(a).all():
        raise ValueError('비정상 계측값')
    return (dict(zip(names, a.T)), constants)


def load_kit(path=DEFAULT):
    # H/W 좌표계 중 접촉점 기준 W만 사용
    path = Path(path)
    rows = []
    inventory = {}
    with tarfile.open(path) as t:
        members = [m for m in t.getmembers() if m.isfile() and m.name.endswith('/Determination of tire properties - Data.zip')]
        if len(members) != 1:
            raise ValueError('KIT 원본 ZIP 확인')
        with zipfile.ZipFile(io.BytesIO(t.extractfile(members[0]).read())) as z:
            files = [n for n in z.namelist() if '/TDX W/' in n and re.search('\\.TD[ABX]$', n, re.I)]
            for n in sorted(files):
                kind = 'long' if '/Tydex - 1 LONG Wsys/' in n else 'side' if '/Tydex - 2 SIDE Wsys/' in n else 'combined'
                d, c = parse_tydex(z.read(n))
                inventory[kind] = inventory.get(kind, 0) + 1
                if kind != 'long':
                    continue
                name = Path(n).name
                run = int(re.search('_(\\d+)\\.TD[ABX]$', name).group(1))
                load = int(re.search('_(\\d+)FZ(\\d+)_', name).group(1)) * 1000 + int(re.search('_(\\d+)FZ(\\d+)_', name).group(2))
                for i in range(len(d['FXW'])):
                    rows.append(dict(
                        run=run,
                        file=name,
                        point=i,
                        load_N=float(d['FZW'][i]),
                        nominal_load_N=load,
                        slip=float(d['LONGSLIP'][i] / 100),
                        force_N=float(d['FXW'][i]),
                        omega_rad_s=float(d['WHROTSPD'][i]),
                        trajectory_velocity_reported=float(d['TRAJVELW'][i]),
                        slip_angle_deg=float(d['SLIPANGL'][i]),
                        pressure_bar=float(c['INFLPRES'])
                    ))
    if len(set((r['run'] for r in rows))) != 12:
        raise ValueError('종방향 시험 12회 확인')
    return (rows, inventory)


def mf(s, b, c, d, e):
    z = b * s
    return d * np.sin(c * np.arctan(z - e * (z - np.arctan(z))))


def physical(s, l, p):
    # 하중별 강성 및 최대 힘 변화 반영
    b, c, mu, e, be, de = p
    ratio = np.asarray(l) / 4000.0
    return mf(s, b * ratio ** be, c, mu * l * ratio ** de, e)


NOM = np.array([12.0, 1.75, 0.85, 0.72, 0.0, 0.0])


def fit_models(s, l, y):
    scale = least_squares(
        lambda p: (physical(s, l, [12, 1.75, p[0], 0.72, 0, 0]) - y) / l,
        [1.0],
        bounds=([0.3], [2.0])
    ).x[0]
    p = least_squares(
        lambda p: (physical(s, l, p) - y) / l,
        [18, 1.7, 1.1, 0.4, 0.3, -0.05],
        bounds=([1, 1, 0.3, -1, -1, -0.5], [100, 2.5, 2, 1, 1, 0.5]),
        max_nfev=3000
    ).x
    return (np.array([12, 1.75, scale, 0.72, 0, 0]), p)


def design(s, l):
    return torch.tensor(np.column_stack([s * 10, np.log(l / 4000)]), dtype=torch.float32)


class CurveNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 24),
            nn.Tanh(),
            nn.Linear(24, 24),
            nn.Tanh(),
            nn.Linear(24, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train(net, x, y, steps, lr, penalty=0.0):
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=penalty)
    for _ in range(steps):
        opt.zero_grad()
        loss = (net(x) - y).square().mean()
        loss.backward()
        opt.step()
    return net


def pred(net, s, l):
    with torch.no_grad():
        return net(design(s, l)).cpu().numpy()


def splits(rows):
    runs = np.array([r['run'] for r in rows])
    load = np.array([r['nominal_load_N'] for r in rows])
    groups = []
    # 같은 하중/방향의 반복 시험을 한 회씩 보류
    for i, test in enumerate(([1, 2, 5, 6, 9, 10], [3, 4, 7, 8, 11, 12])):
        mask = np.isin(runs, test)
        groups.append(('repeat_' + str(i + 1), 'repeat', ~mask, mask))
    for z in (1250, 4000, 6000):
        mask = load == z
        groups.append(('load_' + str(z), 'load_ood', ~mask, mask))
    return groups


def evaluate(rows):
    torch.set_num_threads(1)
    torch.manual_seed(31)
    s = np.array([r['slip'] for r in rows])
    l = np.array([r['load_N'] for r in rows])
    y = np.array([r['force_N'] for r in rows])
    run = np.array([r['run'] for r in rows])
    rng = np.random.default_rng(31)
    # 기존 시뮬레이터의 힘 곡선으로 순수 AI 사전학습
    ss = rng.uniform(-0.55, 0.55, 2500)
    ll = rng.uniform(1000, 7000, 2500)
    base = CurveNet()
    train(
        base,
        design(ss, ll),
        torch.tensor(physical(ss, ll, NOM) / ll, dtype=torch.float32),
        450,
        0.008
    )
    results = []
    points = []
    for name, protocol, tr, te in splits(rows):
        a, b = fit_models(s[tr], l[tr], y[tr])
        ps = physical(s, l, b)
        transfer = CurveNet()
        transfer.load_state_dict(base.state_dict())
        train(
            transfer,
            design(s[tr], l[tr]),
            torch.tensor(y[tr] / l[tr], dtype=torch.float32),
            240,
            0.003,
            0.0001
        )
        torch.manual_seed(53)
        res = CurveNet()
        train(
            res,
            design(s[tr], l[tr]),
            torch.tensor((y[tr] - ps[tr]) / l[tr], dtype=torch.float32),
            180,
            0.003,
            0.002
        )
        # 잔차는 하중 대비 15% 이내로 제한
        vals = dict(
            nominal=physical(s, l, NOM),
            scale_fit=physical(s, l, a),
            physics=ps,
            sim_ai=pred(base, s, l) * l,
            transfer_ai=pred(transfer, s, l) * l,
            hybrid=ps + np.clip(pred(res, s, l), -0.15, 0.15) * l
        )
        results.append(dict(
            id=name,
            protocol=protocol,
            train_runs=sorted(set(run[tr].tolist())),
            test_runs=sorted(set(run[te].tolist())),
            train_points=int(tr.sum()),
            test_points=int(te.sum()),
            parameters=dict(zip(
                ['B', 'C', 'mu4000', 'E', 'B_load_exp', 'mu_load_exp'],
                b.tolist()
            )),
            metrics={k: metrics(v[te], y[te]) for k, v in vals.items()}
        ))
        for i in np.flatnonzero(te):
            points.append(dict(
                fold=name,
                protocol=protocol,
                **rows[i],
                **{k: float(v[i]) for k, v in vals.items()}
            ))
    summary = {}
    for mode in ('repeat', 'load_ood'):
        q = [r for r in points if r['protocol'] == mode]
        ref = np.array([r['force_N'] for r in q])
        summary[mode] = {k: metrics(np.array([r[k] for r in q]), ref) for k in KEYS}
    _, full = fit_models(s, l, y)
    return dict(
        source=SOURCE,
        scope='KIT W-axis processed characteristic curves; not synchronized raw time-series; no real vehicle validation',
        counts=dict(points=len(rows), runs=len(set(run)), loads=sorted(set(l.tolist()))),
        summary=summary,
        folds=results,
        points=points,
        full_fit_parameters=full.tolist(),
        nominal_parameters=NOM.tolist()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, default=DEFAULT)
    a = ap.parse_args()
    rows, inventory = load_kit(a.input)
    report = evaluate(rows)
    report['inventory'] = inventory
    report['archive_sha256'] = hashlib.sha256(a.input.read_bytes()).hexdigest()
    out = ROOT / 'artifacts'
    (out / 'kit_v3.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with (out / 'kit_predictions.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(report['points'][0]))
        w.writeheader()
        w.writerows(report['points'])
    print(json.dumps(
        {'counts': report['counts'], 'inventory': inventory, 'summary': report['summary']},
        indent=2
    ))


if __name__ == '__main__':
    main()
