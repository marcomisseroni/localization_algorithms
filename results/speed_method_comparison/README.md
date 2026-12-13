# Why the onset method gives a usable speed and the scripts of `nrf5340-ble-time-sync` do not (2026-12-13)

`compare.py` (output `compare.txt`): same 2417 hammer hits, 77 known positions, delays of the 6 sensor pairs.
LS speed = least squares of the delays on the path differences over all hits. Spread = std at the same position.

| Delay estimator | Band | Spread | LS speed | Residual RMS | Test localization |
|---|---|---|---|---|---|
| **AIC, causal filter** | 850-2400 Hz | **0.22 ms** | **1595 m/s** | **0.54 ms** | **0.29 m** |
| AIC, zero-phase filter | 850-2400 Hz | 0.28 ms | 1233 m/s | 0.74 ms | 0.41 m |
| `calc_vel_threshold.py` (20 %, zero-phase) | 850-2400 Hz | 0.50 ms | 1269 m/s | 0.87 ms | 0.51 m |
| AIC, causal filter | 300-700 Hz | 0.71 ms | 1300 m/s | 1.72 ms | 0.70 m |
| `calc_vel_threshold.py` as it is | 300-700 Hz | 2.07 ms | 523 m/s | 4.44 ms | 1.00 m |
| `calc_vel_onset.py` (CWT envelope CC) | 350-550 Hz | 0.4-0.6 ms | 258-268 m/s | 5.2-5.7 ms | 0.4-0.9 m, 42-66 % of the hits |
| `calc_vel_onset.py` (CWT envelope CC) | 1200-2300 Hz | 0.6-0.7 ms | 1767-1879 m/s | 1.3-1.6 ms | 1.0 m |

Caveats: hammer, not steps; the scripts were written for two sensors in line with the source, here the source is anywhere and
the physical-sign check is not applied; the speed value depends on the picker (other variants 1200-3000 m/s in
`results/floor_tests/onset_bias.txt`), 1593 m/s is supported by the localization of positions not used in the fit.
