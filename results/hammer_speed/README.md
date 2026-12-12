# Propagation speed from the onset delays of the hammer hits (2026-12-11, `speed_fit.py`)

> **Correction (2026-12-12):** the onsets here use a zero-phase filter (`sosfiltfilt`), which rings before the hit on the
> strong near channels and moves their onset earlier. The dependence of the speed on the distance is an artifact of it.
> With a causal filter one constant speed (1593 m/s) is enough: see "Causal filter" in `results/floor_tests/README.md`.

All 2441 hits with known position (training + validation + test of `data/*/hammer`). Onset of every channel with
the AIC picker (300 samples before / 60 after the labelled peak), delays of the 6 pairs, least squares
tau_ij = (d_j - d_i) / c, with and without a constant offset per sensor. Figure: `delay_vs_path_difference.png`.

| | 100-3500 Hz | 850-2400 Hz |
|---|---|---|
| spread of the delays at the same position (median / P90) | 0.23 / 0.63 ms | 0.28 / 0.44 ms |
| one speed, all hits | 722 m/s, residual RMS 1.88 ms (1.36 m of path) | 1231 m/s, residual RMS 0.74 ms (0.91 m), median 0.36 ms |
| offsets per sensor | <= 0.05 ms, no improvement | <= 0.15 ms, no improvement |
| speed per pair | 651-819 m/s | 1161-1308 m/s |
| hits with all sensors > 1.5 m | 1671 m/s, residual RMS 0.33 ms | 1503 m/s, residual RMS 0.42 ms |
| hits with a sensor < 1.5 m | 606 m/s, residual RMS 2.35 ms | 1160 m/s, residual RMS 0.94 ms |

The delays are repeatable (0.2-0.3 ms at the same position) but a single speed explains them only to ~0.4-0.9 ms
(0.5-1 m of path). In 100-3500 Hz the picker jumps between two arrivals for the far sensors (groups ~5 ms late in
the figure), so one speed is meaningless there. The speed depends on the distance (near sensor ~1160 m/s, far
~1500 m/s in 850-2400 Hz): dispersive floor waves and/or saturation of the near sensor. The offsets per sensor are
small, so it is not a synchronization error.

## Is the floor the problem? (`floor_check.py`, 850-2400 Hz onsets)

Mean residual of the one-speed model per position (77 positions, RMS 0.49 ms); RMS difference between the residuals
of two positions as a function of their distance:

| Distance between positions | 0.5 m | 0.7 m | 1 m | 2 m | 3-6 m |
|---|---|---|---|---|---|
| RMS difference of residuals | 0.36 ms | 0.39 ms | 0.43 ms | 0.56 ms | 0.71 ms |

The misfit grows smoothly with distance (a regular, modelable part) plus a local part of ~0.3 ms between neighbours.

Localization from the delays with ONE speed fitted on the training positions only (grid search of the position,
speed fixed), on positions never used for the fit:

| | Validation median / P90 | Test median / P90 | Test < 0.5 m |
|---|---|---|---|
| all 6 pairs, c = 1218 m/s (all training hits) | 0.56 / 0.80 m | 0.41 / 0.68 m | 61 % |
| all 6 pairs, c = 1529 m/s (training hits far from every sensor) | 0.39 / 0.71 m | 0.40 / 0.71 m | 59 % |
| without the nearest sensor (chosen with the true distance), c = 1529 m/s | 0.78 / 1.37 m | 0.67 / 1.37 m | 34 % |
| CNN, best run (dropout + weight decay) | 0.72 m | 0.59 / 1.16 m | 34 % |

With a single calibrated speed the delays localize unseen positions to ~0.4 m median, better than the CNN and with
no training. The earlier grid search was worse (~0.7 m) because it fitted a free speed per hit.
