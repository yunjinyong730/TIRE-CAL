"""4륜 종방향 차량 모델 및 가상 센서."""
from dataclasses import dataclass
import numpy as np
import json
from pathlib import Path
from functools import lru_cache

DT = 0.01
WINDOW = 21
R0, J0, LOSS0 = (0.31, 1.25, 12.0)
SCENARIOS = ('mixed', 'accel', 'brake', 'transition', 'split_mu')
FAULTS = ('nominal', 'noise', 'drift', 'dropout', 'mixed', 'severe')
WHEELS = ('FL', 'FR', 'RL', 'RR')


@dataclass(frozen=True)
class Config:
    seed: int = 42
    seconds: float = 12.0
    scenario: str = 'mixed'
    fault: str = 'mixed'
    surface: float = 0.85
    mass: float = 1750.0
    tire: str = 'pacejka'
    speed_kmh: float = 76.0
    variation: float = 1.0


@lru_cache(maxsize=1)
def kit_parameters():
    path = Path(__file__).resolve().parents[1] / 'artifacts/kit_v3.json'
    return json.loads(path.read_text())['full_fit_parameters']


def tire_force(slip, load, mu, stiffness=12.0, kind='pacejka'):
    if kind == 'kit_dry':
        # 실측 건조 곡선 기반 가상 환경, 노면 변화는 가상 배율
        b, c, m, e, be, de = kit_parameters()
        ratio = np.asarray(load) / 4000.0
        z = b * ratio ** be * slip
        return mu / 0.85 * m * load * ratio ** de * np.sin(c * np.arctan(z - e * (z - np.arctan(z))))
    # 평가용 Brush 모델은 학습용 Magic Formula와 분리
    if kind == 'brush':
        z = np.clip(stiffness * slip / 3.0, -1.0, 1.0)
        return mu * load * (3 * z - 3 * z * np.abs(z) + z ** 3)
    z = stiffness * slip
    return mu * load * np.sin(1.75 * np.arctan(z - 0.72 * (z - np.arctan(z))))


def _commands(t, cfg, rng):
    # 각 휠 토크를 따로 제어하는 EV 가정
    knots = np.arange(0, cfg.seconds + 2, 0.55)
    vals = 0.45 * rng.uniform(-450, 520, (len(knots), 4)) + 0.55 * rng.uniform(-420, 480, len(knots))[:, None]
    if cfg.scenario == 'accel':
        vals = np.abs(vals) + 80
    if cfg.scenario == 'brake':
        vals = -np.abs(vals) - 100
    if cfg.scenario == 'transition':
        vals = np.abs(vals) + 140
    if cfg.scenario == 'split_mu':
        vals = np.abs(vals) + 180
    vals[0] = 0
    return np.column_stack([np.interp(t, knots, vals[:, i]) for i in range(4)])


def simulate(cfg):
    if cfg.scenario not in SCENARIOS or cfg.fault not in FAULTS or cfg.tire not in ('pacejka', 'brush', 'kit_dry'):
        raise ValueError('지원하지 않는 시험 조건')
    rng = np.random.default_rng(cfg.seed)
    n = int(round(cfg.seconds / DT))
    t = np.arange(n) * DT
    sub = 5
    h = DT / sub
    tt = np.arange(n * sub) * h
    torque = _commands(tt, cfg, rng)
    # 반경, 관성, 손실 토크는 차량마다 달라짐
    rad = R0 * (1 + rng.uniform(-0.035, 0.035, 4) * cfg.variation)
    inertia = J0 * (1 + rng.uniform(-0.16, 0.16, 4) * cfg.variation)
    loss = LOSS0 * (1 + rng.uniform(-0.35, 0.35, 4) * cfg.variation)
    stiff = rng.uniform(9, 17, 4)
    tau = rng.uniform(0.025, 0.065, 4)
    gain = 1 + rng.uniform(-0.055, 0.055, 4) * cfg.variation
    v = cfg.speed_kmh / 3.6
    w = v / rad
    f = np.zeros(4)
    ax = 0.0
    omega = np.zeros((n, 4))
    alpha = omega.copy()
    force = omega.copy()
    load = omega.copy()
    slip = omega.copy()
    muarr = omega.copy()
    drive = omega.copy()
    brake = omega.copy()
    speed = np.zeros(n)
    accel = np.zeros(n)
    for j in range(n * sub):
        u = torque[j].copy()
        if v < 4.0:
            u = np.maximum(u, 0.0)
        mu = np.full(4, cfg.surface)
        if cfg.scenario == 'transition' and tt[j] >= cfg.seconds * 0.48:
            mu *= 0.35
        if cfg.scenario == 'split_mu':
            mu[[0, 2]] *= 0.35
        df = cfg.mass * ax * 0.52 / 2.75
        fzf = np.clip(cfg.mass * 9.81 * 0.53 - df, cfg.mass * 9.81 * 0.15, cfg.mass * 9.81 * 0.85)
        fz = np.array([fzf / 2, fzf / 2, (cfg.mass * 9.81 - fzf) / 2, (cfg.mass * 9.81 - fzf) / 2])
        k = (rad * w - v) / max(abs(v), 2.0)
        target = tire_force(k, fz, mu, stiff, cfg.tire)
        f += h * (target - f) / tau
        dw = (u * gain - rad * f - loss * np.tanh(w / 3.0)) / inertia
        ax = (f.sum() - 0.38 * v * v - 90.0) / cfg.mass
        if j % sub == 0:
            i = j // sub
            omega[i] = w
            alpha[i] = dw
            force[i] = f
            load[i] = fz
            slip[i] = k
            muarr[i] = mu
            speed[i] = v
            accel[i] = ax
            drive[i] = np.maximum(u, 0.0)
            brake[i] = np.maximum(-u, 0.0)
        w = w + h * dw
        v = max(1.0, v + h * ax)
    # 계측 가능한 신호만 추론에 전달
    raw = omega.copy()
    mask = np.ones_like(raw)
    imu = accel.copy()
    dr = drive.copy()
    br = brake.copy()
    frng = np.random.default_rng(cfg.seed + 100003)
    if cfg.fault != 'nominal':
        strength = 1.8 if cfg.fault == 'severe' else 1.0
        raw += frng.normal(0, 0.18 * strength, raw.shape)
        imu += frng.normal(0, 0.09 * strength, n)
        dr += frng.normal(0, 4 * strength, dr.shape)
        br += frng.normal(0, 4 * strength, br.shape)
        if cfg.fault in ('drift', 'mixed', 'severe'):
            raw = raw * (1 + frng.uniform(-0.012, 0.012, 4) * strength) + frng.uniform(-0.65, 0.65, 4) * strength
            raw += t[:, None] / cfg.seconds * frng.uniform(-1.4, 1.4, 4) * strength
            imu += frng.uniform(-0.15, 0.15) * strength
        if cfg.fault in ('dropout', 'mixed', 'severe'):
            for _ in range(5 if cfg.fault == 'severe' else 3):
                start = frng.integers(30, max(31, n - 50))
                length = frng.integers(5, 35 if cfg.fault == 'severe' else 18)
                wheel = frng.integers(0, 4)
                mask[start:start + length, wheel] = 0
    raw = np.round(raw / 0.025) * 0.025
    # 결측은 직전 수신값으로 채우고 mask 별도 유지
    for i in range(1, n):
        raw[i] = np.where(mask[i] > 0, raw[i], raw[i - 1])
    return dict(
        t=t,
        omega=omega,
        alpha=alpha,
        force=force,
        load=load,
        slip=slip,
        mu=muarr,
        speed=speed,
        accel=accel,
        raw=raw,
        mask=mask,
        imu=imu,
        drive=np.maximum(dr, 0),
        brake=np.maximum(br, 0),
        config=cfg
    )
