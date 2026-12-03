"""KIT 적합 곡선을 가상 차량의 타이어 모델로 적용."""
import json
import numpy as np
from .evaluate import ROOT, load_model, evaluate_run, metrics
from .sim import Config, WINDOW
from .v2 import load_edge, QuantEdge, predict_v2


def benchmark():
    net = load_model(ROOT / 'artifacts/model_v1.pt')
    edge = load_edge()
    q = QuantEdge(edge)
    rows = []
    refs = []
    preds = {k: [] for k in ('raw', 'filter', 'v1', 'v2')}
    # 기존 학습 및 평가와 다른 seed 사용
    for i, (scenario, fault) in enumerate((
        ('mixed', 'nominal'),
        ('mixed', 'mixed'),
        ('brake', 'mixed'),
        ('accel', 'severe'),
        ('mixed', 'drift'),
        ('brake', 'severe')
    )):
        cfg = Config(
            seed=12500 + i,
            seconds=8,
            scenario=scenario,
            fault=fault,
            tire='kit_dry',
            surface=0.85,
            mass=1850 + i * 80,
            speed_kmh=70 + i * 5
        )
        r, p, _ = evaluate_run(net, cfg)
        v = predict_v2(edge, r, q)
        ref = r['force'][WINDOW - 1:]
        d = {'raw': p['raw'], 'filter': p['filter'], 'v1': p['hybrid'], 'v2': v['edge_int8']}
        refs.append(ref)
        for k in d:
            preds[k].append(d[k])
        rows.append(dict(
            seed=cfg.seed,
            scenario=scenario,
            fault=fault,
            metrics={k: metrics(a, ref) for k, a in d.items()}
        ))
    ref = np.concatenate(refs)
    return dict(
        scope='synthetic vehicle trials using KIT fitted dry-asphalt curve; not measured vehicle data',
        runs=rows,
        force_samples=int(ref.size),
        overall={k: metrics(np.concatenate(v), ref) for k, v in preds.items()}
    )


if __name__ == '__main__':
    r = benchmark()
    (ROOT / 'artifacts/kit_sim.json').write_text(json.dumps(r, indent=2))
    print(json.dumps(r['overall'], indent=2))
