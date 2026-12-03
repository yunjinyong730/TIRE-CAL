import torch
from torch import nn
from .sim import R0, J0, LOSS0


class TireNet(nn.Module):

    def __init__(self, dim=278):
        super().__init__()
        self.cal = nn.Sequential(
            nn.Linear(dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )
        self.res = nn.Sequential(
            nn.Linear(dim + 2, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        self.register_buffer('scale', torch.tensor([2.0, 40.0]))
        self.register_buffer('res_scale', torch.tensor([80.0, 120.0]))

    def calibrate(self, x, b):
        # 회전 속도와 미분값을 같이 보정
        return b[..., :2] + self.cal(x) * self.scale

    def forward(self, x, b):
        c = self.calibrate(x, b)
        f = (b[..., 2] - J0 * c[..., 1] - LOSS0) / R0
        d = self.res(torch.cat([x, c / self.res_scale], -1)).squeeze(-1) * 250.0
        return (c, f, f + d)
