# Band energies per node as a localization feature (hammer, 2026-12-13, `band_energy.py`, `band_energy.txt`)

2437 real hits, 77 positions, 5-fold CV by position. Feature: log energy in 8 bands (150-3400 Hz, log spaced) per node, minus the mean
over the 4 nodes band by band. Small MLP (64-64, mean of 3 seeds, fixed epochs). Z axis only (the only one recorded).

| Method | Median | P90 | < 0.5 m |
|---|---|---|---|
| level only, no bands (4 values) | 0.51 m | 0.84 m | 49 % |
| energy per band, 10 ms window | 0.44 m | 0.78 m | 57 % |
| energy per band, 60 ms window | 0.47 m | 0.84 m | 53 % |
| delays + one speed, grid search | 0.34 m | 0.70 m | 71 % |
| delays + energy 10 ms in one MLP | 0.40 m | 0.74 m | 64 % |
| **mean of the two estimates (grid on the delays, MLP on the energy 10 ms)** | **0.32 m** | **0.58 m** | **83 %** |

The gain of the combination is in the large errors, not in the median. Not tested: footsteps, spectrograms. The moved hits (`hammer_x100*`)
keep the amplitudes of the recorded position p with target q, and the random gain per sensor hides them: an energy branch must be
trained on real hits without gain.
