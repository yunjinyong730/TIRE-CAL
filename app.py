"""TIRE-CAL 연구용 대시보드 서버."""
from pathlib import Path
import json
import io
import csv
import logging
from functools import lru_cache
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import numpy as np
from tirecal.sim import Config, WINDOW, SCENARIOS, FAULTS, WHEELS
from tirecal.evaluate import load_model, evaluate_run, ROOT, metrics, NAMES
from tirecal.v2 import load_edge, QuantEdge, predict_v2

app = FastAPI(title='TIRE-CAL | Virtual Tire Lab')
app.mount('/static', StaticFiles(directory=ROOT / 'web'), name='static')


@lru_cache
def model():
    return load_model(ROOT / 'artifacts/model_v1.pt')


@lru_cache
def edge():
    net = load_edge()
    return (net, QuantEdge(net))


@app.get('/')
def home():
    return FileResponse(ROOT / 'web/index.html')


@app.get('/api/benchmark')
def bench():
    return json.loads((ROOT / 'artifacts/benchmark.json').read_text())


@app.get('/api/training')
def training():
    return json.loads((ROOT / 'artifacts/training.json').read_text())


class Trial(BaseModel):
    engine: str = 'edge_int8'
    seed: int = Field(42, ge=0, le=1000000)
    seconds: float = Field(12, ge=3, le=20)
    scenario: str = 'mixed'
    fault: str = 'mixed'
    surface: float = Field(0.85, ge=0.1, le=1.0)
    mass: float = Field(1750, ge=1200, le=2500)
    tire: str = 'pacejka'
    speed_kmh: float = Field(76, ge=30, le=120)
    variation: float = Field(1.0, ge=0, le=2.0)


def run_trial(trial):
    cfg = Config(**trial.model_dump(exclude={'engine'}))
    r, p, m = evaluate_run(model(), cfg)
    s = slice(WINDOW - 1, None)
    if trial.engine not in ('v1', 'edge_int8'):
        raise ValueError('모델 선택 확인')
    if trial.engine == 'edge_int8':
        net, q = edge()
        v = predict_v2(net, r, q)
        p.update(
            hybrid=v['edge_int8'],
            calibrated=v['edge_calibrated'],
            omega=v['edge_omega'],
            alpha=v['edge_alpha']
        )
        m = {k: metrics(p[k], r['force'][s]) for k in NAMES}
    data = {k: np.asarray(v[s]).round(5).tolist() for k, v in r.items() if k != 'config'}
    data['pred'] = {k: v.round(5).tolist() for k, v in p.items()}
    data['metrics'] = m
    data['wheel_metrics'] = [{k: metrics(p[k][:, i], r['force'][s, i]) for k in NAMES} for i in range(4)]
    data['config'] = trial.model_dump()
    return data


@app.post('/api/trial')
def trial(trial: Trial):
    try:
        return run_trial(trial)
    except ValueError as e:
        return JSONResponse({'error': str(e)}, status_code=422)
    except Exception as e:
        logging.exception('Trial failed')
        return JSONResponse({'error': f'{type(e).__name__}: {e}'}, status_code=500)


@app.get('/api/v2')
def benchmark_v2():
    return json.loads((ROOT / 'artifacts/benchmark_v2.json').read_text())


@app.get('/api/measured')
def measured():
    return json.loads((ROOT / 'artifacts/measured.json').read_text())


@app.get('/api/edge')
def edge_report():
    p = ROOT / 'artifacts/mcu_measured.json'
    return dict(
        host=json.loads((ROOT / 'artifacts/host_parity.json').read_text()),
        mcu=json.loads(p.read_text()) if p.exists() else None
    )


@app.get('/api/kit')
def kit_report():
    return json.loads((ROOT / 'artifacts/kit_v3.json').read_text())


@app.get('/api/kit/simulation')
def kit_sim_report():
    return json.loads((ROOT / 'artifacts/kit_sim.json').read_text())
