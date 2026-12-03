import numpy as np
from tirecal.sim import Config, simulate, tire_force, WINDOW
from tirecal.features import features
from tirecal.evaluate import load_model, predict


def test_force_curve():
    for k in ('pacejka', 'brush'):
        f = tire_force(np.array([-0.2, 0, 0.2]), 4000, 0.8, kind=k)
        assert f[0] < 0 and f[1] == 0 and (f[2] > 0) and (max(abs(f)) <= 3200)


def test_simulation():
    r = simulate(Config(seconds=3))
    assert r['force'].shape == (300, 4)
    assert np.isfinite(r['force']).all()
    assert np.allclose(r['load'].sum(1), 1750 * 9.81)


def test_causality():
    r = simulate(Config(seconds=3))
    args = [r[k].copy() for k in ('raw', 'mask', 'imu', 'drive', 'brake')]
    x, b = features(*args)
    args[0][150:] += 100
    x2, b2 = features(*args)
    assert np.array_equal(x[:150 - WINDOW + 1], x2[:150 - WINDOW + 1])
    assert np.array_equal(b[:150 - WINDOW + 1], b2[:150 - WINDOW + 1])


def test_inference():
    r = simulate(Config(seconds=3))
    p = predict(load_model(), *(r[k] for k in ('raw', 'mask', 'imu', 'drive', 'brake')))
    assert p['hybrid'].shape == (300 - WINDOW + 1, 4)
    assert np.isfinite(p['hybrid']).all()


def test_stream_matches_batch():
    from tirecal.stream import VirtualSensor
    r = simulate(Config(seconds=3))
    net = load_model()
    s = VirtualSensor(net)
    out = []
    for i in range(40):
        x = s.update(r['raw'][i], r['mask'][i], r['imu'][i], r['drive'][i], r['brake'][i])
        if x is not None:
            out.append(x['force_N'])
    p = predict(net, *(r[k][:40] for k in ('raw', 'mask', 'imu', 'drive', 'brake')))
    assert np.allclose(out, p['hybrid'], atol=0.001)


def test_replay(tmp_path):
    from tirecal.replay import export_sample, replay
    src = tmp_path / 'in.csv'
    dst = tmp_path / 'out.csv'
    export_sample(src)
    replay(src, dst)
    assert np.loadtxt(dst, delimiter=',', skiprows=1).shape == (1180, 13)
