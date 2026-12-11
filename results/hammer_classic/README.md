# Classical localizers on the hammer test set (2026-12-11)

Test set `data/test/hammer` (12 positions, 348 hits usable). Detection replaced by the labelled `arrivals`
(oracle cut: 720 samples before, 1000 after the peak), so only localization is compared. `amp_thr` with the default
parameters gives one long event per recording on these data (12 estimates in total).

| Method | Band | Median | P90 | < 0.5 m |
|---|---|---|---|---|
| CNN `hammer.pt` (first training, from scratch, ws) | 850-1250 | 0.76 m | 1.31 m | 23 % |
| `bf_gcc_ls`, c = 900 ... 1800 m/s (`classic_oracle.py`) | 850-1250 | 1.5-2.5 m, only 7-16 / 348 estimates | | |
| `wv_tdoa_mlt`, v 800-2000 m/s (`classic_oracle.py`) | 850-1250 | 1.48 m (182 / 348 estimates) | 2.57 m | 10 % |
| TDOA grid search, position + speed 800-2000 (`tdoa_grid*.py`), CC / PHAT | 850-1250 | 1.49 / 1.46 m | 2.57 / 2.28 m | 11 / 9 % |
| same | 850-2400 | 0.97 / 1.23 m | 2.11 / 2.11 m | 18 / 11 % |
| same | 300-3000 | 1.06 / 1.21 m | 2.01 / 2.00 m | 9 / 10 % |
| same | 100-3500 | 1.05 / 1.04 m | 2.13 / 2.05 m | 11 / 18 % |
| always the room centre | | 1.5 m | | |

`bf_gcc_ls` rejects almost every estimate (consistency check of `least_squares`: range from sensor 1 within 10 %).
In the grid search the best speed is often at the limits of the range (800 or 2000 m/s): the delays are not
explained by straight paths at one speed. In 850-1250 Hz the correlation is also ambiguous (peaks every ~1 ms,
delays up to ~5 ms). No delay-based method goes below ~1 m median; the CNN (0.76 m) is better than all of them.
