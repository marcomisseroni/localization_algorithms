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

## Fingerprinting (kNN on the training hits, 2026-12-11)

| Features | Band | Validation median | Test median |
|---|---|---|---|
| GCC / GCC-PHAT of the 6 pairs, cosine (`knn_fingerprint.py`), best k | 850-2400 | 1.26 m | 1.33 m |
| same | 850-1250 | 1.80 m | 1.70 m |
| log RMS of the 4 channels minus their mean, 4 numbers (`knn_amplitude.py`), k = 1 | 850-1250 | 0.71 m | 0.50 m |
| log peak of the 4 channels, k = 1 | 850-1250 | 1.00 m | 0.71 m |
| CNN first run / with dropout 0.2 + weight decay 1e-2 | 850-1250 | 0.85 / 0.72 m | 0.76 m / - |

The relative amplitudes of the 4 channels alone (no timing) localize as well as the CNN; the correlation shapes
(delays) do not. 1-NN on a 0.5 m grid cannot go below ~0.5 m (it returns a training position), so the test median
0.50 m is that floor. Likely the CNN uses mostly the amplitude ratios (kept by the max-abs window normalization):
not verified on the network itself.

## Delays from the ONSET of the hit (AIC picker per channel, `onset_tdoa.py`, 2026-12-11)

Segment 300 samples before / 60 after the labelled peak, zero-phase band-pass, AIC onset per channel, 6 pair delays.

| Band | Spread at the same position (median / P90) | Spread between positions | kNN val / test (best k) | Grid position + speed val / test |
|---|---|---|---|---|
| 100-3500 Hz | 0.23 / 0.76 ms | 3.36 ms | 0.45 / 0.45 m | 0.64 / 0.70 m |
| 850-2400 Hz | 0.28 / 0.45 ms | 1.62 ms | 0.50 / 0.46 m | 0.46 / 0.69 m |
| 850-1250 Hz | 1.18 / 1.62 ms | 3.55 ms | 1.00 / 0.71 m | 1.15 / 1.00 m |

The onsets are repeatable in a wide band and localize as well as the amplitudes (kNN at the 0.5 m grid floor), and
even a straight-path one-speed model gives ~0.65-0.70 m with no training. In 850-1250 Hz the onset is smeared by the
narrow band (ringing), spread 1.2 ms: the delays are lost there. The correlation of the whole hit (above) is
dominated by the tail and does not carry them either.
