import numpy as np
from tirecal.v2 import load_edge, QuantEdge, predict_v2
from tirecal.sim import Config, simulate, WINDOW
from tirecal.measured import validate_curve, validate_vehicle
from tirecal.evaluate import ROOT


def test_quantized_output():
    r = simulate(Config(seconds=3, seed=777, tire='brush'))
    p = predict_v2(load_edge(), r)
    assert p['edge_int8'].shape == (300 - WINDOW + 1, 4)
    assert np.isfinite(p['edge_int8']).all()
    assert len(QuantEdge(load_edge()).layers) == 3


def test_measured_curve():
    r = validate_curve(ROOT / 'data/salehi_fig18_digitized.csv')
    assert r['fit_points'] == 22 and r['test_points'] == 11
    assert r['metrics']['fitted']['rmse'] < r['metrics']['baseline']['rmse']


def test_v2_causal():
    r = simulate(Config(seconds=3))
    net = load_edge()
    p = predict_v2(net, r)['edge_int8']
    r['raw'][160:] += 40.0
    q = predict_v2(net, r)['edge_int8']
    assert np.allclose(p[:160 - WINDOW + 1], q[:160 - WINDOW + 1], atol=0.0001)


def test_vehicle_csv(tmp_path):
    # 가상 데이터로 외부 CSV 인터페이스만 검증
    from tirecal.sim import WHEELS
    r = simulate(Config(seconds=3))
    path = tmp_path / 'vehicle.csv'
    header = ['t', 'imu'] + [f'{k}_{w}' for k in [
        'omega',
        'mask',
        'drive',
        'brake',
        'force_ref'
    ] for w in WHEELS]
    np.savetxt(
        path,
        np.column_stack([
            r['t'],
            r['imu'],
            r['raw'],
            r['mask'],
            r['drive'],
            r['brake'],
            r['force']
        ]),
        delimiter=',',
        header=','.join(header),
        comments=''
    )
    result = validate_vehicle(path)
    assert result['samples'] == (300 - WINDOW + 1) * 4


def test_v2_api():
    from fastapi.testclient import TestClient
    from app import app
    c = TestClient(app)
    for path in ['/api/v2', '/api/measured', '/api/edge']:
        assert c.get(path).status_code == 200
    for engine in ['v1', 'edge_int8']:
        r = c.post('/api/trial', json={'seconds': 3, 'engine': engine})
        assert r.status_code == 200 and len(r.json()['pred']['hybrid']) == 280
