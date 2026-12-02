# V2 Results

## Data partition
- Synthetic training: 110 runs (5000–5109); validation 25 (6000–6024).
- Legacy 24 runs: same V1 benchmark seeds, 74,880 force samples. Fresh OOD 12 runs: seeds 9000–9023 by groups (37,440 samples). Brush reference model excluded from training. Legacy cases are a previously observed benchmark; fresh cases are held out from training/validation.
- Domain randomization: mass 1250–2450 kg, speed 40–115 km/h, μ 0.18–1.0, variation 0.4–2.5; six fault types. Loss combines force, angular acceleration, omega. Best checkpoint by validation loss; no test selection.

## RMSE (N)
| Scenario | Filter | V1 | V2 FP32 | V2 INT8 weights |
|---|---:|---:|---:|---:|
| Nominal | 23.75 | 20.77 | 20.86 | 20.73 |
| Noise | 31.74 | 30.15 | 31.42 | 31.55 |
| Drift | 30.25 | 27.63 | 28.46 | 28.39 |
| Dropout | 27.22 | 26.22 | 31.25 | 31.35 |
| Braking | 36.04 | 31.64 | 33.76 | 33.83 |
| Road transition | 58.38 | 56.68 | 57.61 | 60.84 |
| Split μ / OOD | 79.73 | 84.07 | 82.72 | 84.69 |
| Unseen tire / OOD | 50.01 | 47.54 | 54.09 | 54.10 |
| New split μ | 103.21 | 109.08 | 108.74 | 114.32 |
| New low grip | 175.57 | 164.38 | 122.59 | 124.68 |
| New high load | 88.74 | 81.49 | 82.71 | 82.61 |
| overall | 45.82 | 45.19 | 46.69 | 47.64 |
| legacy_ood | 66.55 | 68.29 | 69.89 | 71.06 |
| fresh_ood | 128.26 | 123.23 | 105.98 | 108.69 |

V2 reduces fresh OOD RMSE 11.8% vs V1 and max absolute error 70.1%. Most RMSE benefit comes from New low grip. Legacy OOD RMSE worsens 4.0%; legacy overall worsens 5.4%. Fresh P95 worsens from 220.49 to 223.59 N. Quantization worsens fresh RMSE 105.98 → 108.69 N. No universal superiority claim.

## Measured curve
22 fit + 11 held-out markers. Baseline 304.59 N vs fitted 155.29 N (49.0%). Approximate reading of a single measured curve, no raw KIT data. Fit and evaluation points from same curve, not independent tire/vehicle. E reaches lower bound; identification is not unique.

## Embedded
Parameters 7,147; mixed-precision learned arrays 7,448 B; MAC/wheel 7,104. Python/C++ 1,120 outputs compared, max error 0.00147 N. CPU timing in `benchmark_v2.json` (kernel only, not full pipeline). Arduino board not available; target compilation and actual timing/memory unverified.

## Verification
11 automated Python tests passed. Native C++ host parity passed. Browser rendering with actual API response snapshots tested: tabs, theme, engine selection, replay; direct browser networking blocked, localhost end-to-end browser connection not verified. API TestClient verified endpoints and v1/v2 trials.
