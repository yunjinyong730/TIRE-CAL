import json
import numpy as np
from tirecal.kit import load_kit, splits, physical, NOM, ROOT
from tirecal.sim import tire_force


def test_tydex_scaled_and_unique():
    rows, inventory = load_kit()
    assert len(rows) == 365 and inventory == dict(long=12, side=8, combined=12)
    assert len({(r['run'], r['point']) for r in rows}) == 365
    q = next((r for r in rows if r['run'] == 10 and r['point'] == 0))
    assert q['slip'] == -0.05 and q['force_N'] == -1026 and np.isclose(q['omega_rad_s'], 66.97)


def test_grouped_no_leakage():
    rows, _ = load_kit()
    runs = np.array([r['run'] for r in rows])
    loads = np.array([r['nominal_load_N'] for r in rows])
    coverage = {k: np.zeros(len(rows)) for k in ('repeat', 'load_ood')}
    for _, mode, tr, te in splits(rows):
        assert not set(runs[tr]) & set(runs[te])
        assert not (tr & te).any()
        coverage[mode] += te
        if mode == 'load_ood':
            assert not set(loads[tr]) & set(loads[te])
    assert all((np.all(a == 1) for a in coverage.values()))


def test_kit_physics_and_artifact():
    r = json.loads((ROOT / 'artifacts/kit_v3.json').read_text())
    s = np.array([-0.1, 0.0, 0.1])
    l = np.full(3, 4000.0)
    assert np.allclose(
        tire_force(s, l, 0.85, kind='kit_dry'),
        physical(s, l, r['full_fit_parameters'])
    )
    assert len(r['points']) == 730 and r['summary']['repeat']['physics']['rmse'] < r['summary']['repeat']['nominal']['rmse']


def test_kit_api():
    from fastapi.testclient import TestClient
    from app import app
    c = TestClient(app)
    assert c.get('/api/kit').json()['counts']['points'] == 365
    assert c.get('/api/kit/simulation').status_code == 200
    r = c.post('/api/trial', json={'seconds': 3, 'tire': 'kit_dry'})
    assert r.status_code == 200 and len(r.json()['pred']['hybrid']) == 280
