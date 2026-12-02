# TIRE-CAL v3 | KIT validation

## 1. Data and scope

Original KIT release archive supplied by the user, DOI 10.35097/p0rr2jc5wmf0drf8. 12 longitudinal W-coordinate runs, 365 clustered measurement points, 1250 / 4000 / 6000 N, dry asphalt, 2.4 bar, one tire. Lateral and combined-slip curves inventoried but not trained on. The archive does not contain unprocessed synchronized longitudinal time series. Slalom CSVs are simulations. See `data/README.md` for data and license.

## 2. Grouped validation

All data used for learning/parameter fitting are disjoint from each fold's held-out run IDs. Each protocol covers each measured point once; do not pool the two protocols as independent observations. In the repeat protocol both directions and all loads are represented in each train/test set. In the load OOD protocol, one complete load level is excluded. The 4000 N test is interpolation in load; 1250 and 6000 N are extrapolation in load. Same tire type/specimen and dry road; no external test cohort. Model settings are fixed in code; this is cross-validation, not a separately locked external test.

Six comparisons:
- Nominal: original v2 Magic Formula B=12, C=1.75, peak force coefficient 0.85, E=0.72; no KIT fit.
- Scale-only: fit peak coefficient only, per training fold.
- Load-aware: constrained nonlinear least squares for B,C,mu,E and two load exponents, loss normalized by Fz.
- Simulation-only AI: 2→24→24→1 MLP trained on synthetic nominal force curves.
- Fine-tuned AI: same MLP initialized from simulation and adapted using only KIT training runs.
- Hybrid: load-aware model plus a separately trained MLP residual, limited to ±0.15 Fz. Not the v2 vehicle virtual sensor model; uses known measured slip and load.

| RMSE (N) | Nominal | Scale-only | Load-aware | Sim AI | Fine-tuned | Hybrid |
|---|---:|---:|---:|---:|---:|---:|
| Repeat pooled | 873.54 | 355.47 | 126.41 | 880.86 | 134.57 | 121.74 |
| Load OOD pooled | 873.54 | 357.77 | 150.01 | 880.86 | 204.77 | 147.19 |
| 1250 N holdout | 302.26 | 55.37 | 93.14 | 302.30 | 113.28 | 89.53 |
| 4000 N holdout | 904.34 | 288.70 | 151.36 | 901.63 | 137.53 | 149.74 |
| 6000 N holdout | 1485.55 | 697.82 | 231.12 | 1509.36 | 382.53 | 227.12 |

Hybrid reduces RMSE vs nominal 86.1% (repeat) / 83.2% (load OOD), but the majority of improvement comes from physical calibration. Against fitted physics the gains are only 3.7% / 1.9%; MAE slightly worsens. Scale-only is better at 1250 N and fine-tuned AI is better at 4000 N. The transfer comparison vs simulation-only MLP is 84.7% / 76.8% reduction; comparison does not establish benefit over training from scratch. Exact metrics, fold parameters, predictions and input hash are in `artifacts/kit_v3.json`.

## 3. Virtual vehicle bridge

Full-data load-aware fit [21.27495, 1.49097, 1.07637, 0.60937, 0.38424, -0.04080] is used only by `kit_dry` virtual tire selection. At slider 0.85 the fit corresponds to the measured dry curve; other slider values multiply it by a relative factor, not a validated wet/ice model. Load outside measured 1250–6000 N is extrapolation. The fitted curve is steady state; relaxation and vehicle dynamics remain synthetic. Existing v1/v2 estimators are frozen and do not receive slip, Fz or mu as inputs.

| 6 new simulated runs, 18,720 wheel points | RMSE (N) |
|---|---:|
| Raw dynamics | 131.68 |
| Causal filter | 33.15 |
| V1 | 35.05 |
| V2 INT8 weights | 38.77 |

The filter wins; v2 underperforms v1 on this simulated domain. Do not claim the real KIT curve calibration improved the deployed vehicle AI. This is a stress test of the original estimators, not a real vehicle validation or v3 vehicle model retraining.

## 4. Edge and portability

V2 Arduino deployment code, INT8 weights / FP32 activations and host parity artifacts preserved unchanged. Real MCU latency/RAM/Flash and actual vehicle data remain unverified. NumPy 1.26.4 pinned for Python <3.13 to avoid older macOS PyTorch NumPy ABI issues; newer Python uses compatible newer PyTorch/NumPy branch. Startup checks the actual bridge. API returns concrete error messages. 15 automated tests passed on development environment; actual Mac installation not tested. UI tested with Chromium using actual FastAPI TestClient responses; no claim of live Mac browser testing.
