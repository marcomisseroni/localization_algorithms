# Why the CNN did not learn from the moved windows (2026-12-12, `arch_test.py`, `seeds_test.py`)

Run A on ws (`shift_max_m` 6.0, gain +-15 dB, best epoch 5): val median 1.99 m. Always answering the room centre gives
2.06 m on validation and 1.50 m on test, so the network learned nothing. Reproduced here: same data, loss and
optimizer, only the input and the first layers change. Error = median over the frames with a hit, real windows (not
through `evaluate`). Delays destroyed = every channel shifted by a random +-40 samples.

| Input | First layers | Seed, epochs | Val | Val, delays destroyed | Test | Test, delays destroyed |
|---|---|---|---|---|---|---|
| waveform | current (kernel 5, stride 2, pool 5) | 0, 40 | 2.06 m | 2.06 m | | |
| log envelope per channel | current | 0, 40 | 2.06 m | 2.06 m | | |
| waveform | wide (kernel 65, stride 2, no early pool) | 0, 30 | 2.06 m | 2.06 m | 1.50 m | 1.50 m |
| **log envelope per channel** | **wide** | 0, 30 | **0.40 m** | 2.25 m | **0.34 m** | 2.27 m |
| | | 1, 30 | 0.41 m | 2.34 m | 0.35 m | 2.33 m |
| | | 2, 30 | 0.43 m | 2.41 m | 0.30 m | 2.33 m |

- Both changes are needed. The current first block reduces the signal to steps of 10 samples (1.3 ms), while the delays
  are within +-27 samples and have to be read to ~2 samples.
- Log envelope: log of the power smoothed over 5 samples, zero mean and unit variance per channel over the window. It
  removes the gain of the channel and makes the onset of weak and strong channels comparable.
- Same size as the current network (464k vs 455k parameters); ~4 s per epoch on an RTX 3060 Laptop.
- References on test: current CNN with gain only 0.48 m (through `evaluate`), delays + one speed 0.29 m.
- Not done: evaluation through `evaluate`, footsteps.

## 5-fold cross validation over the 77 positions (`crossval.py`, `crossval.txt`, `crossval.npz`)

Folds by position, every position tested once by a model that never saw it; fixed epochs (wide 30, current 60, constant
LR), no early stopping; speed fitted on the training folds (1580-1605 m/s). Real hits, error per frame / hit.

| Method | Median | P90 | < 0.5 m | Median, border / inside | Median, delays destroyed |
|---|---|---|---|---|---|
| delays + one speed (no network) | 0.34 m | 0.70 m | 71 % | 0.29 / 0.37 m | |
| **wide network, moved windows + gain** | **0.40 m** | **0.62 m** | **74 %** | 0.49 / 0.35 m | 2.25 m |
| current network, gain only | 0.61 m | 1.14 m | 32 % | 0.87 / 0.54 m | 0.65 m |
| always centre | 1.58 m | 2.24 m | 5 % | | |

Paired over the positions: wide better than current in 63 of 77, median difference 0.20 m (bootstrap 95 % 0.13-0.31);
wide vs delays not clearly different (delays 0.08 m lower, 95 % from 0.14 lower to 0.02 higher). Errors of the positions
almost uncorrelated between the methods (wide-delays 0.16, wide-current 0.11).
