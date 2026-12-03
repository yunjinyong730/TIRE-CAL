"""가상 시험 및 회차 단위 독립 평가."""
import json
import time
import platform
from pathlib import Path
import numpy as np
import torch
from .sim import Config, simulate, WINDOW, DT, WHEELS
from .features import features, physics
from .model import TireNet

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['raw', 'filter', 'calibrated', 'hybrid']


def load_model(path=ROOT / 'artifacts/model.pt'):
    torch.set_num_threads(1)
    ck = torch.load(path, map_location='cpu', weights_only=True)
    net = TireNet(ck['dim'])
    net.load_state_dict(ck['state_dict'])
    return net.eval()


@torch.inference_mode()
def predict(net, raw, mask, imu, drive, brake):
    x, b = features(raw, mask, imu, drive, brake)
    c, p, h = net(torch.from_numpy(x), torch.from_numpy(b))
    raw_alpha = np.diff(raw, axis=0) / DT
    return dict(
        raw=physics(b[:, :, 2], raw_alpha[WINDOW - 2:]),
        filter=physics(b[:, :, 2], b[:, :, 1]),
        calibrated=p.numpy(),
        hybrid=h.numpy(),
        omega=c.numpy()[:, :, 0],
        alpha=c.numpy()[:, :, 1],
        filter_alpha=b[:, :, 1],
        filter_omega=b[:, :, 0],
        raw_alpha=raw_alpha[WINDOW - 2:]
    )


def metrics(a, b):
    e = np.asarray(a) - np.asarray(b)
    return dict(
        rmse=float(np.sqrt(np.mean(e ** 2))),
        mae=float(np.mean(abs(e))),
        p95=float(np.quantile(abs(e), 0.95)),
        max=float(np.max(abs(e)))
    )


def evaluate_run(net, cfg):
    r = simulate(cfg)
    p = predict(net, r['raw'], r['mask'], r['imu'], r['drive'], r['brake'])
    ref = r['force'][WINDOW - 1:]
    return (r, p, {k: metrics(p[k], ref) for k in NAMES})


def benchmark(net):
    cases = [
        ('Nominal', 'mixed', 'nominal', 'pacejka', 0.85, 1.0),
        ('Noise', 'mixed', 'noise', 'pacejka', 0.85, 1.0),
        ('Drift', 'mixed', 'drift', 'pacejka', 0.85, 1.0),
        ('Dropout', 'mixed', 'dropout', 'pacejka', 0.85, 1.0),
        ('Braking', 'brake', 'mixed', 'pacejka', 0.75, 1.0),
        ('Road transition', 'transition', 'mixed', 'pacejka', 0.8, 1.0),
        ('Split μ / OOD', 'split_mu', 'severe', 'brush', 0.65, 1.6),
        ('Unseen tire / OOD', 'mixed', 'severe', 'brush', 0.55, 1.6)
    ]
    rows = []
    all_ref = []
    all_pred = {k: [] for k in NAMES}
    om = {k: [] for k in ['raw', 'filter', 'hybrid']}
    al = {k: [] for k in om}
    omref = []
    alref = []
    for i, (name, scenario, fault, tire, mu, var) in enumerate(cases):
        ref = []
        pp = {k: [] for k in NAMES}
        for j in range(3):
            cfg = Config(
                seed=3000 + i * 10 + j,
                seconds=8,
                scenario=scenario,
                fault=fault,
                tire=tire,
                surface=mu,
                variation=var,
                mass=2250 if tire == 'brush' else 1850,
                speed_kmh=90
            )
            r, p, m = evaluate_run(net, cfg)
            ref.append(r['force'][WINDOW - 1:])
            omref.append(r['omega'][WINDOW - 1:])
            alref.append(r['alpha'][WINDOW - 1:])
            for k in NAMES:
                pp[k].append(p[k])
                all_pred[k].append(p[k])
            om['raw'].append(r['raw'][WINDOW - 1:])
            om['filter'].append(p['filter_omega'])
            om['hybrid'].append(p['omega'])
            al['raw'].append(p['raw_alpha'])
            al['filter'].append(p['filter_alpha'])
            al['hybrid'].append(p['alpha'])
        ref = np.concatenate(ref)
        all_ref.append(ref)
        rows.append(dict(
            scenario=name,
            runs=3,
            ood=tire == 'brush',
            metrics={k: metrics(np.concatenate(pp[k]), ref) for k in NAMES}
        ))
    ref = np.concatenate(all_ref)
    result = dict(
        source='synthetic only',
        test_runs=24,
        seed_start=3000,
        force_samples=int(ref.size),
        overall={k: metrics(np.concatenate(v), ref) for k, v in all_pred.items()},
        omega={k: metrics(np.concatenate(v), np.concatenate(omref)) for k, v in om.items()},
        alpha={k: metrics(np.concatenate(v), np.concatenate(alref)) for k, v in al.items()},
        scenarios=rows
    )
    r = simulate(Config(seconds=2))
    x, b = features(r['raw'], r['mask'], r['imu'], r['drive'], r['brake'])
    xt = torch.from_numpy(x[-1:])
    bt = torch.from_numpy(b[-1:])
    timings = []
    pipeline = []
    with torch.inference_mode():
        for _ in range(40):
            net(xt, bt)
        for _ in range(300):
            t = time.perf_counter_ns()
            net(xt, bt)
            timings.append((time.perf_counter_ns() - t) / 1000000.0)
            t = time.perf_counter_ns()
            predict(
                net,
                r['raw'][-WINDOW:],
                r['mask'][-WINDOW:],
                r['imu'][-WINDOW:],
                r['drive'][-WINDOW:],
                r['brake'][-WINDOW:]
            )
            pipeline.append((time.perf_counter_ns() - t) / 1000000.0)

    def lat(x):
        return dict(
            mean=float(np.mean(x)),
            p99=float(np.quantile(x, 0.99)),
            max=float(max(x)),
            deadline_misses=int(np.sum(np.array(x) > 10))
        )
    result['runtime'] = dict(
        device='CPU / ' + platform.machine(),
        threads=1,
        batch='4 wheels / 1 time step',
        samples=300,
        model=lat(timings),
        pipeline=lat(pipeline),
        parameters=sum((p.numel() for p in net.parameters())),
        model_bytes=(ROOT / 'artifacts/model.pt').stat().st_size
    )
    return result


if __name__ == '__main__':
    result = benchmark(load_model())
    (ROOT / 'artifacts/benchmark.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps({k: result[k] for k in ['overall', 'omega', 'alpha', 'runtime']}, indent=2))
