"""실차 추론에 필요한 입력만 구성."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .sim import DT, WINDOW, R0, J0, LOSS0

# 과거 21개 샘플을 이용한 끝점 2차 회귀
_x = np.arange(-WINDOW + 1, 1) * DT
_poly = np.linalg.pinv(np.column_stack([np.ones(WINDOW), _x, _x ** 2]))


def physics(torque, alpha):
    return (torque - J0 * alpha - LOSS0) / R0


def _windows(x):
    return sliding_window_view(x, WINDOW, axis=0).swapaxes(-1, -2)


def features(raw, mask, imu, drive, brake):
    raw = np.asarray(raw)
    mask = np.asarray(mask)
    imu = np.asarray(imu)
    drive = np.asarray(drive)
    brake = np.asarray(brake)
    n = len(raw)
    if n < WINDOW:
        raise ValueError('최소 21개 샘플 필요')
    if any((x.shape != (n, 4) for x in (raw, mask, drive, brake))) or imu.shape != (n,):
        raise ValueError('입력 shape 확인 필요')
    if not all((np.isfinite(x).all() for x in (raw, mask, imu, drive, brake))):
        raise ValueError('입력에 NaN/Inf 포함')
    w = _windows(raw)
    m = _windows(mask)
    tor = drive - brake
    tw = _windows(tor)
    aw = _windows(imu[:, None])
    feats = []
    bases = []
    for k in range(4):
        # 대상 휠을 첫 번째 채널로 정렬 (모든 휠에 동일 모델 적용)
        order = [k, k ^ 1, k ^ 2, k ^ 3]
        ww = w[:, :, order]
        mm = m[:, :, order]
        twk = tw[:, :, order]
        omega = ww[:, :, 0] @ _poly[0]
        alpha = ww[:, :, 0] @ _poly[1]
        cur = ww[:, -1:, 0:1]
        z = np.concatenate([(ww - cur) / 12.0, mm, twk / 500.0, aw / 5.0], axis=2)
        base = np.column_stack([omega, alpha, tor[WINDOW - 1:, k], ww[:, -1, 0]])
        stat = np.column_stack([
            omega / 80.0,
            alpha / 120.0,
            base[:, 2] / 500.0,
            mm[:, :, 0].mean(1),
            aw[:, -1, 0] / 5.0
        ])
        feats.append(np.column_stack([z.reshape(len(z), -1), stat]))
        bases.append(base)
    return (np.stack(feats, 1).astype('float32'), np.stack(bases, 1).astype('float32'))


def targets(run):
    return np.stack(
        [run['omega'][WINDOW - 1:], run['alpha'][WINDOW - 1:], run['force'][WINDOW - 1:]],
        axis=-1
    ).astype('float32')
