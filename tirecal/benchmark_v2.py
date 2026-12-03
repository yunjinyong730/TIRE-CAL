"""기존 벤치마크 재현 및 신규 OOD 독립 시험."""
import json
import time
import platform
import numpy as np
import torch
from .sim import Config, simulate, WINDOW
from .features import features
from .evaluate import load_model, predict, metrics, ROOT
from .v2 import load_edge, QuantEdge, predict_v2


def benchmark():
    v1 = load_model(ROOT / 'artifacts/model_v1.pt')
    v2 = load_edge()
    q = QuantEdge(v2)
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
    names = ['raw', 'filter', 'hybrid', 'edge_fp32', 'edge_int8']
    rows = []
    allp = {k: [] for k in names}
    allr = []
    oodp = {k: [] for k in names}
    oodr = []
    freshp = {k: [] for k in names}
    freshr = []

    def run(cfgs, name, ood, fresh):
        ref = []
        pred = {k: [] for k in names}
        for cfg in cfgs:
            r = simulate(cfg)
            p = predict(v1, r['raw'], r['mask'], r['imu'], r['drive'], r['brake'])
            p.update(predict_v2(v2, r, q))
            ref.append(r['force'][WINDOW - 1:])
            for k in names:
                pred[k].append(p[k])
        ref = np.concatenate(ref)
        pred = {k: np.concatenate(v) for k, v in pred.items()}
        rows.append(dict(
            scenario=name,
            runs=len(cfgs),
            ood=ood,
            fresh=fresh,
            metrics={k: metrics(v, ref) for k, v in pred.items()}
        ))
        aa, rr = (freshp, freshr) if fresh else (allp, allr)
        rr.append(ref)
        for k in names:
            aa[k].append(pred[k])
        if ood and (not fresh):
            oodr.append(ref)
            for k in names:
                oodp[k].append(pred[k])
    for i, (name, scenario, fault, tire, mu, var) in enumerate(cases):
        run(
            [Config(
                seed=3000 + i * 10 + j,
                seconds=8,
                scenario=scenario,
                fault=fault,
                tire=tire,
                surface=mu,
                variation=var,
                mass=2250 if tire == 'brush' else 1850,
                speed_kmh=90
            ) for j in range(3)],
            name,
            tire == 'brush',
            False
        )
    for i, (name, scenario, mu, var) in enumerate([
        ('New split μ', 'split_mu', 0.45, 2.3),
        ('New low grip', 'transition', 0.27, 2.3),
        ('New high load', 'mixed', 0.8, 2.7)
    ]):
        run(
            [Config(
                seed=9000 + i * 10 + j,
                seconds=8,
                scenario=scenario,
                fault='severe',
                tire='brush',
                surface=mu,
                variation=var,
                mass=2400,
                speed_kmh=105
            ) for j in range(4)],
            name,
            True,
            True
        )

    def agg(p, r):
        return {k: metrics(np.concatenate(v), np.concatenate(r)) for k, v in p.items()}
    r = simulate(Config(seconds=2))
    x, b = features(r['raw'], r['mask'], r['imu'], r['drive'], r['brake'])
    x = x[-1:]
    b = b[-1:]
    times = []
    for _ in range(500):
        t = time.perf_counter_ns()
        q(x, b)
        times.append((time.perf_counter_ns() - t) / 1000000.0)
    result = dict(
        source='synthetic',
        legacy_runs=24,
        fresh_ood_runs=12,
        legacy_samples=int(np.concatenate(allr).size),
        fresh_samples=int(np.concatenate(freshr).size),
        overall=agg(allp, allr),
        legacy_ood=agg(oodp, oodr),
        fresh_ood=agg(freshp, freshr),
        scenarios=rows,
        runtime=dict(
            parameters=sum((p.numel() for p in v2.parameters())),
            weight_bytes=sum((w.nbytes + s.nbytes + b.nbytes for w, s, b in q.layers)),
            fp32_weight_bytes=sum((p.numel() * 4 for p in v2.parameters())),
            cpu_kernel_p99_ms=float(np.quantile(times, 0.99)),
            cpu_kernel_mean_ms=float(np.mean(times)),
            device=platform.machine(),
            macs_per_wheel=278 * 24 + 24 * 16 + 16 * 3
        )
    )
    (ROOT / 'artifacts/benchmark_v2.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    r = benchmark()
    print(json.dumps(
        {k: r[k] for k in ['overall', 'legacy_ood', 'fresh_ood', 'runtime']},
        indent=2
    ))
