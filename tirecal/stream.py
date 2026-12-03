"""100 Hz 스트리밍 추론 예제."""
from collections import deque
import numpy as np
from .sim import WINDOW
from .evaluate import load_model, predict


class VirtualSensor:

    def __init__(self, model=None):
        self.model = load_model() if model is None else model
        self.buffer = deque(maxlen=WINDOW)
        self.last_omega = None

    def update(self, omega, valid, imu_ax, drive, brake):
        omega, valid, drive, brake = [np.asarray(v, dtype=float) for v in (omega, valid, drive, brake)]
        if any((v.shape != (4,) for v in (omega, valid, drive, brake))):
            raise ValueError('FL, FR, RL, RR 순서로 4개 값 필요')
        if not np.isin(valid, [0, 1]).all() or np.any(drive < 0) or np.any(brake < 0):
            raise ValueError('mask 또는 토크 값 확인 필요')
        if not all((np.isfinite(v).all() for v in (omega, drive, brake, imu_ax))):
            raise ValueError('NaN/Inf 입력 불가')
        if self.last_omega is None and (not valid.all()):
            return None
        if self.last_omega is not None:
            omega = np.where(valid, omega, self.last_omega)
        self.last_omega = omega.copy()
        self.buffer.append((omega.copy(), valid.copy(), float(imu_ax), drive.copy(), brake.copy()))
        if len(self.buffer) < WINDOW:
            return None
        # 최초 0.2초 이력 확보 후 현재 시점 힘 추정
        p = predict(self.model, *[np.asarray(col) for col in zip(*self.buffer)])
        return {
            'omega': p['omega'][-1],
            'alpha': p['alpha'][-1],
            'force_N': p['hybrid'][-1],
            'valid_fraction': np.mean([r[1] for r in self.buffer], axis=0)
        }
