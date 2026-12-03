"""실험 회차 단위 분할 및 모델 학습."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .sim import Config, simulate, SCENARIOS, FAULTS
from .features import features, targets
from .model import TireNet

ROOT = Path(__file__).resolve().parents[1]


def make_data(count, start):
    rng = np.random.default_rng(start)
    xx = []
    bb = []
    yy = []
    for i in range(count):
        cfg = Config(
            seed=start + i,
            seconds=8.0,
            scenario=SCENARIOS[i % 5],
            fault=FAULTS[(i // 5 + i) % 5],
            surface=float(rng.uniform(0.32, 0.98)),
            mass=float(rng.uniform(1500, 2100)),
            speed_kmh=float(rng.uniform(65, 105))
        )
        r = simulate(cfg)
        x, b = features(r['raw'], r['mask'], r['imu'], r['drive'], r['brake'])
        xx.append(x[::2].reshape(-1, x.shape[-1]))
        bb.append(b[::2].reshape(-1, 4))
        yy.append(targets(r)[::2].reshape(-1, 3))
    return tuple((torch.from_numpy(np.concatenate(z)) for z in (xx, bb, yy)))


def fit(out, epochs=10, train_runs=45, val_runs=10):
    torch.manual_seed(2026)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    start = time.time()
    tr = make_data(train_runs, 1000)
    va = make_data(val_runs, 2000)
    net = TireNet(tr[0].shape[-1])
    history = []
    for phase in ('calibration', 'residual'):
        for p in net.cal.parameters():
            p.requires_grad_(phase == 'calibration')
        for p in net.res.parameters():
            p.requires_grad_(phase == 'residual')
        opt = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, net.parameters()),
            lr=0.0015,
            weight_decay=0.0001
        )
        best = float('inf')
        state = None

        def loss(x, b, y):
            c, phy, f = net(x, b)
            if phase == 'calibration':
                return nn.functional.smooth_l1_loss(
                    (c - y[:, :2]) / torch.tensor([1.0, 25.0]),
                    torch.zeros_like(c)
                )
            return nn.functional.smooth_l1_loss((f - y[:, 2]) / 200.0, torch.zeros_like(f))
        for ep in range(epochs):
            net.train()
            total = 0.0
            order = torch.randperm(len(tr[0]))
            for ix in order.split(1024):
                l = loss(*(z[ix] for z in tr))
                opt.zero_grad()
                l.backward()
                opt.step()
                total += l.item() * len(ix)
            net.eval()
            with torch.no_grad():
                vl = float(loss(*va))
            history.append(dict(phase=phase, epoch=ep + 1, train=total / len(order), val=vl))
            if vl < best:
                best = vl
                state = {k: v.clone() for k, v in net.state_dict().items()}
            print(f'{phase} {ep + 1:02d} train={total / len(order):.4f} val={vl:.4f}', flush=True)
        net.load_state_dict(state)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': net.state_dict(), 'dim': tr[0].shape[-1]}, out / 'model.pt')
    meta = dict(
        seed=2026,
        train_runs=train_runs,
        val_runs=val_runs,
        train_seed_start=1000,
        val_seed_start=2000,
        train_samples=len(tr[0]),
        val_samples=len(va[0]),
        epochs_per_stage=epochs,
        seconds=round(time.time() - start, 2),
        parameters=sum((p.numel() for p in net.parameters())),
        history=history,
        source='synthetic'
    )
    (out / 'training.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    return meta


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--train-runs', type=int, default=45)
    p.add_argument('--out', default=str(ROOT / 'artifacts'))
    a = p.parse_args()
    fit(a.out, a.epochs, a.train_runs)
