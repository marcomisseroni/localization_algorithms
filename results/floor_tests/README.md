# Floor tests on the hammer hits (2026-12-11, `floor_tests.py`, `repeated_position.py`, output in `output.txt`)

> **Correction (2026-12-12):** the onsets here use a zero-phase filter (`sosfiltfilt`), which rings before the hit on the
> strong near channels and moves their onset earlier. The dependence of the speed on the distance is an artifact of it.
> With a causal filter one constant speed (1593 m/s) is enough: see "Causal filter" in `results/floor_tests/README.md`.

Onset delays (AIC, 850-2400 Hz) of all 2441 hammer hits, 77 positions. No training. Models calibrated on the
training positions only and tested by localizing (grid search) the validation / test positions.
Repeatability of the delays at the same position: 0.28 ms.

## 1. Where the one-speed model fails (`residual_map.png`, `residual_vs_distance.png`)
Per-sensor arrival-time residual of the one-speed model (1231 m/s). The large errors (up to 0.8 ms) are at positions
< 1 m from a sensor (arrival there earlier than the model predicts); corr(residual RMS, distance to nearest sensor) =
-0.61. Elsewhere the residuals are patchy, +-0.2-0.4 ms, with no clear zone (no wall, beam or joint stands out).

## 2.+3. Richer travel-time models (calibrated on training)

| Model | Val median | Test median / P90 | Test < 0.5 m | Per-position residual | Residual diff. neighbours 0.5 / 1 / 2 / 3-6 m |
|---|---|---|---|---|---|
| one speed (1218 m/s) | 0.56 m | 0.41 / 0.68 m | 61 % | 0.49 ms | 0.36 / 0.43 / 0.56 / 0.71 ms |
| one speed, far hits (1496 m/s) | 0.41 m | 0.40 / 0.71 m | 59 % | 0.57 ms | 0.34 / 0.40 / 0.54 / 0.77 ms |
| elliptic anisotropy | 0.55 m | 0.42 / 0.67 m | 61 % | 0.48 ms | 0.36 / 0.42 / 0.55 / 0.71 ms |
| **speed vs distance t(d)** | **0.41 m** | **0.30 / 0.67 m** | **77 %** | **0.30 ms** | **0.32 / 0.34 / 0.38 / 0.39 ms** |
| anisotropy + t(d) | 0.34 m | 0.32 / 0.86 m | 72 % | 0.28 ms | 0.31 / 0.33 / 0.37 / 0.36 ms |

- Anisotropy: the best ellipse has an axis ratio of 0.95-1.15 and does not improve the fit or the localization. The
  floor is not direction-dependent.
- Speed vs distance: the travel-time curve t(d) is steep near the source (apparent speed ~300-550 m/s at 0.5-1.5 m)
  and ~1400-1650 m/s beyond 1.5 m. This explains the whole smooth part of the misfit: after t(d), the residual
  difference between positions no longer grows with their distance. The cause (near-field wave, dispersion, picker
  behaviour on the loud near channel) is not determined.
- What is left: ~0.3 ms per position, spatially uncorrelated at the 0.5 m grid scale. It is not noise (mean of
  ~30 hits, noise ~0.05 ms) and not recording-specific. At the centre (2, 2), recorded 5 times at different times,
  the residual pattern is the same in all 5 recordings (differences ~0.1 ms against ~0.25 ms residual). So it is a
  property of the point, on a scale smaller than 0.5 m. A 0.5 m grid cannot learn it, so it limits any method to
  roughly 0.3 m on unseen positions.

## 3b. Speed vs frequency (`speed_vs_band.png`): inconclusive
Onsets and envelope peaks in narrow bands (850-1200 / 1200-1700 / 1700-2400 / 2400-3400 Hz) give residuals of
1-3 ms, worse than the wide band: narrow bands smear the onset. The speeds (onset ~1000 m/s, envelope 1800-3500 m/s,
no trend) are not reliable, so dispersion is neither confirmed nor excluded. A phase-based method is needed.

## 3c. Phase velocity per frequency (`phase_velocity.py`, `phase_velocity.png`, `phase_velocity.txt`)
Cross-spectra of the sensor pairs with both sensors >= 2 m from the hit (7479 pairs). Window 70 samples (9 ms)
around the hit peak; longer windows include reflections and lower the coherence. For each frequency, the coherence
of the phases is computed over all pairs as a function of a trial speed.
- 200-560 Hz: clear ridge (coherence 0.4-0.6). Phase speed 750 -> 1300 m/s, fitted c ~ f^0.52, as expected for
  bending waves. Caveats: this is also the band of the floor resonance (~440 Hz), and the 9 ms window smears the
  frequencies by ~110 Hz.
- Above ~600 Hz: coherence < 0.2, no speed can be read. A random delay error of 0.3 ms (the local residual of
  section 2) predicts coherence exp(-(2 pi f 0.3 ms)^2 / 2) = 0.64 / 0.17 / 0.02 at 500 / 1000 / 1500 Hz, close to
  the measured 0.42 / 0.16 / 0.10. So the same local ~0.3 ms effect is what prevents the estimate above ~600 Hz.

## 4. Amplitude vs distance (clipped channels excluded)
- Sensor gains: within +-2 dB, so the coupling is similar on the 4 sensors.
- Decay: 350-650 Hz, n = 2.07 with a = -0.32 /m; 850-2400 Hz, n = 2.30 with a = -0.05 /m. Model residual 2.4-3.1 dB.
  The decay is much steeper than the sim assumption (decay_exponent 0.5, attenuation 0.32 /m).
- Clipping: 107 of 9764 channels are clipped (full scale ~3.9), 23 % of the channels with the source < 0.75 m.

## Causal filter (`onset_bias.py`, `causal_residual.py`, outputs in the `.txt` files)
Same hits, AIC onsets in 850-2400 Hz, models fitted on training. t(d) - t(2 m) in ms:

| Filter | 0.5 m | 1 m | 1.5 m | 3 m | 4 m | 5 m |
|---|---|---|---|---|---|---|
| zero-phase | -2.81 | -1.28 | -0.34 | +0.70 | +1.31 | +1.99 |
| causal | -1.24 | -0.73 | -0.30 | +0.60 | +1.19 | +1.81 |
| constant 1500 m/s | -1.00 | -0.67 | -0.33 | +0.67 | +1.33 | +2.00 |

| Model | Val median / P90 | Test median / P90 | Residual per position (RMS) |
|---|---|---|---|
| zero-phase, one speed 1218 m/s | 0.56 / 0.80 m | 0.41 / 0.68 m | 0.49 ms |
| zero-phase, t(d) | 0.41 / 0.60 m | 0.30 / 0.67 m | 0.30 ms |
| **causal, one speed 1593 m/s** | **0.29 / 0.54 m** | **0.29 / 0.71 m** | 0.31 ms |
| causal, t(d) | 0.27 / 0.53 m | 0.29 / 0.74 m | 0.30 ms |

Delay spread at the same position 0.22 ms (zero-phase 0.28). The ~0.3 ms residual per position remains with the causal
filter. Equal-SNR noise and threshold pickers are worse (bias or large spread). `noise_vs_cues.py` and
`tilt_delay_check.py` in `results/hammer_ablation/` also use the zero-phase filter: not redone with the causal one.
