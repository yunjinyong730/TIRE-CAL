# Data provenance / KIT v3

## KIT original distribution (included)

Bühler, Philipp (2025). *Tire’s force transmission characteristic on dry asphalt measured at the inner drum test bench of KIT*. Karlsruhe Institute of Technology. Contributors Meng Zhang and Martin Gießler. DOI: https://doi.org/10.35097/p0rr2jc5wmf0drf8

License: CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/). Rights holders: Karlsruhe Institute of Technology, Philipp Bühler, Martin Gießler. `kit/10.35097-p0rr2jc5wmf0drf8.tar` is the unchanged archive supplied by the user. `artifacts/kit_predictions.csv` and the points in `artifacts/kit_v3.json` adapt the KIT measurements by scaling TYDEX channels, selecting W-axis longitudinal curves, converting percent slip to fraction, adding fold labels and model predictions. These data adaptations retain CC BY-NC-SA 4.0. Use for noncommercial research/portfolio; confirm permission before commercial use, and retain attribution and license on redistribution. Original report and metadata inside archive.

## Data audit

- ZIP contains `Tire properties/KIT_PLOT_DATA/TDX H` and `TDX W`. W = road contact coordinate system. H/W are alternate coordinate representations, not independent tests.
- W contains 12 LONG, 8 SIDE and 12 COMB files. Only LONG is used in the v3 regression. 365 finite points, 12 run IDs, nominal Fz 1250/4000/6000 N, 2.4 bar, zero nominal slip angle/camber, one 205/55 R17 summer tire, dry asphalt. Source report pp. 4–6, 13–16.
- The report distinguishes time-scale raw data and clustered, nominal-load-scaled characteristic curves (`Plot`). This archive contains only `KIT_PLOT_DATA` and a simulated slalom CSV. The slalom README explicitly says simulation, not real car measurement.
- LONGSLIP: file units percent, scale 0.01; parser multiplies by 0.01 then divides by 100 to get fraction. FXW/FZW: N, scale 1. WHROTSPD: rad/s, scale 0.01. TRAJVELW is preserved as reported after scale but not used for modeling or slip recomputation: reported magnitudes and wheel speed/radius are not consistent with the listed m/s convention without further clarification. No timestamp, IMU, drive torque or brake torque in longitudinal files. No angular acceleration inferred from curve row order.
- No row-level random split. Repeat fold 1 tests run IDs 1,2,5,6,9,10; repeat fold 2 tests the rest. Load OOD holds all 4 runs at one load out. Each point tested once per protocol. Same tire specimen/road; no independent tire or vehicle validation.

## Reproduce

```bash
python -m tirecal.kit
python -m tirecal.kit_sim
```

The first command parses the TAR/ZIP without extraction and writes grouped held-out metrics and predictions; the second uses a full-data fit only for virtual vehicle exploration. Never use that full-data fit to report held-out KIT accuracy. The original archive hash is in `kit_v3.json`.

## Legacy sources and external vehicle evaluation

See `docs/DATA_v2.md` for the Salehi graph digitization and synchronized vehicle CSV contract. Those historical results remain in `artifacts/measured.json` and `/api/measured`, but are replaced by KIT results in the main Measured Data tab. For real synchronized 100 Hz vehicle records with wheel speed, mask, IMU, drive/brake torque and force reference per wheel, run `python -m tirecal.measured --vehicle FILE --out vehicle_metrics.json`. The input interface is tested with simulation only, not real vehicle data.
