# Measured data / source

## Published curve (included)

Salehi, M., Noordermeer, J. W. M., Reuvekamp, L. A. E. M., & Blume, A. (2021). Understanding Test Modalities of Tire Grip and Laboratory-Road Correlations with Modeling. Tribology Letters 69:116. https://doi.org/10.1007/s11249-021-01490-2

Source: Fig. 18, bottom-left, page 14. https://ris.utwente.nl/ws/portalfiles/portal/267880840/Salehi_2021_Understanding_test_modalities_of_ti.pdf#page=14

CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ . Original authors credited. `salehi_fig18_digitized.csv` is an adaptation: manual approximate pixel-to-axis reading of selected black measured markers, converting kN to N, adding fit/test split. Not original samples; no time, wheel torque, load, temperature or signed slip information. Axis pixel mapping and selected points are in `digitize_fig18.py`. Rough reading error: a few pixels (tens to ~100 N); the dense low-slip markers are omitted. It is not a replacement for original sensor measurements. The 11 test points are held out from the same curve (interpolation), not a separate tire or trial. B/C/D/E fitting may be non-identifiable; E reaches lower bound. Do not interpret these coefficients as a validated material or real vehicle tire model.

## KIT dataset (not included)

Bühler, P. (2025). Tire’s force transmission characteristic on dry asphalt measured at the inner drum test bench of KIT. https://doi.org/10.35097/p0rr2jc5wmf0drf8 . CC BY-NC-SA 4.0. Download from official repository on a connected machine. Original data inaccessible in this environment. No KIT metrics are claimed. Inspect coordinate system, slip definitions, load conditions, group by run or tire and convert to SI; do not merge simulated slalom data with measured trials. The project does not assume its raw column names.

## Standard curve CSV

`slip_abs,force_abs_N,group` (fraction, N, `fit` or `test`). One consistent tire/load/road condition per file. Fit/test preferably separate run for raw data; if data is only a single sweep, report within-curve validation. No fake CSV provided as real measurements.

## Synchronized vehicle CSV

`t,imu,omega_FL,omega_FR,omega_RL,omega_RR,mask_FL,mask_FR,mask_RL,mask_RR,drive_FL,drive_FR,drive_RL,drive_RR,brake_FL,brake_FR,brake_RL,brake_RR,force_ref_FL,force_ref_FR,force_ref_RL,force_ref_RR`

100 Hz, SI; timestamps in s; IMU m/s²; omega rad/s; torque Nm; reference force N. Mask 0/1, first sample all valid. All inputs and references finite; invalid speed values are forward-filled. Force references used only for scoring. Real reference sensor and time synchronization mandatory. CLI: `python -m tirecal.measured --vehicle FILE --out metrics.json`. The input interface was tested using synthetic data only.
