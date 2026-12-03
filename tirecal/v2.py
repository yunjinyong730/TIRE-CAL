"""도메인 랜덤화 및 MCU용 경량 가상 센서."""
import numpy as np
import torch
from torch import nn
from .sim import Config, simulate, WINDOW, DT, R0, J0, LOSS0
from .features import features, targets, physics
from .evaluate import metrics, load_model, ROOT
import json
import time


class EdgeNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(278, 24),
            nn.ReLU(),
            nn.Linear(24, 16),
            nn.ReLU(),
            nn.Linear(16, 3)
        )

    def forward(self, x, b):
        # 보정량과 물리 잔차를 한 번에 계산
        y = self.net(x)
        c = b[..., :2] + y[..., :2] * x.new_tensor([2.0, 40.0])
        f = (b[..., 2] - J0 * c[..., 1] - LOSS0) / R0
        return (c, f, f + 250.0 * y[..., 2])


def make_data(n, start):
    rng = np.random.default_rng(start)
    a = []
    b = []
    c = []
    for i in range(n):
        # Brush와 최종 시험 seed는 학습에서 제외
        scenario = ['mixed', 'accel', 'brake', 'transition', 'split_mu'][i % 5]
        fault = ['nominal', 'noise', 'drift', 'dropout', 'mixed', 'severe'][(i // 5 + i) % 6]
        cfg = Config(
            seed=start + i,
            seconds=8,
            scenario=scenario,
            fault=fault,
            surface=float(rng.uniform(0.18, 1.0)),
            mass=float(rng.uniform(1250, 2450)),
            speed_kmh=float(rng.uniform(40, 115)),
            variation=float(rng.uniform(0.4, 2.5))
        )
        r = simulate(cfg)
        x, z = features(r['raw'], r['mask'], r['imu'], r['drive'], r['brake'])
        y = targets(r)
        a.append(x[::2].reshape(-1, 278))
        b.append(z[::2].reshape(-1, 4))
        c.append(y[::2].reshape(-1, 3))
    return [torch.from_numpy(np.concatenate(q)) for q in (a, b, c)]


def fit(epochs=18):
    torch.manual_seed(2612)
    torch.set_num_threads(2)
    tr = make_data(110, 5000)
    va = make_data(25, 6000)
    model = EdgeNet()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    best = float('inf')
    hist = []
    # 힘 오차와 각가속도 오차 동시 최소화

    def loss(x, b, y):
        c, _, f = model(x, b)
        e = (f - y[:, 2]) / 100.0
        alpha = (c[:, 1] - y[:, 1]) / 15.0
        omega = (c[:, 0] - y[:, 0]) / 2.0
        return (e.square() + 0.25 * alpha.square() + 0.08 * omega.square()).mean()
    for ep in range(epochs):
        model.train()
        t = 0
        for ix in torch.randperm(len(tr[0])).split(2048):
            l = loss(*(z[ix] for z in tr))
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            t += l.item() * len(ix)
        model.eval()
        with torch.no_grad():
            v = float(loss(*va))
        hist.append(dict(epoch=ep + 1, train=t / len(tr[0]), val=v))
        print(ep + 1, round(t / len(tr[0]), 4), round(v, 4), flush=True)
        if v < best:
            best = v
            state = {k: q.clone() for k, q in model.state_dict().items()}
    model.load_state_dict(state)
    torch.save({'state_dict': state}, ROOT / 'artifacts/edge.pt')
    (ROOT / 'artifacts/training_v2.json').write_text(json.dumps(
        dict(
            train_runs=110,
            val_runs=25,
            history=hist,
            train_seed=5000,
            val_seed=6000,
            parameters=sum((p.numel() for p in model.parameters()))
        ),
        indent=2
    ))
    return model


def load_edge():
    net = EdgeNet()
    net.load_state_dict(torch.load(
        ROOT / 'artifacts/edge.pt',
        map_location='cpu',
        weights_only=True
    )['state_dict'])
    return net.eval()


class QuantEdge:
    """INT8 가중치, FP32 활성화. MCU 커널과 동일 연산."""

    def __init__(self, net):
        self.layers = []
        for layer in net.net:
            if isinstance(layer, nn.Linear):
                w = layer.weight.detach().numpy()
                scale = np.maximum(np.max(np.abs(w), axis=1) / 127.0, 1e-09).astype('float32')
                q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype('int8')
                self.layers.append((q, scale, layer.bias.detach().numpy().copy()))

    def __call__(self, x, b):
        y = x
        for i, (q, s, bias) in enumerate(self.layers):
            y = y @ q.astype('float32').T * s + bias
            if i < 2:
                y = np.maximum(y, 0)
        c = b[..., :2] + y[..., :2] * np.array([2.0, 40.0], dtype='float32')
        p = physics(b[..., 2], c[..., 1])
        return (c, p, p + 250 * y[..., 2])


@torch.inference_mode()
def predict_v2(net, r, quant=None):
    x, b = features(r['raw'], r['mask'], r['imu'], r['drive'], r['brake'])
    c, p, h = net(torch.from_numpy(x), torch.from_numpy(b))
    q = quant or QuantEdge(net)
    qc, qp, qh = q(x, b)
    return dict(
        edge_fp32=h.numpy(),
        edge_int8=qh,
        edge_calibrated=qp,
        edge_alpha=qc[..., 1],
        edge_omega=qc[..., 0]
    )


if __name__ == '__main__':
    fit()
