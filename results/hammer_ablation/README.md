# What the CNN uses (hammer test set, checkpoint `hammer.pt` epoch 62: dropout 0.2, weight decay 1e-2), 2026-12-11

`cnn_ablation.py`: every test recording is changed before the band-pass filter, then localized as in `evaluate.py`
(Raw detector + CNNAttention). Shifts and permutations: 3 random draws per recording.

| Input | Median | P90 | < 0.5 m |
|---|---|---|---|
| unchanged | 0.59 m | 1.16 m | 34 % |
| channels equalized to the same RMS in the band (relative amplitudes removed, delays kept) | 1.66 m | 3.13 m | 6 % |
| channels shifted by random +-10 samples (+-1.3 ms, delays changed, amplitudes kept) | 0.64 m | 1.18 m | 30 % |
| channels shifted by random +-40 samples (+-5.2 ms, more than the largest physical delay) | 0.72 m | 1.33 m | 25 % |
| channels permuted at random (control) | 1.86 m | 3.55 m | 16 % |
| always the room centre | 1.5 m | | |

Per position (unchanged): (0,3) 1.20, (0.5,0.5) 0.08, (1,0) 0.26, (1.5,2.5) 0.80, (2,0.5) 0.52, (2,2.5) 0.80,
(2.5,1) 0.57, (2.5,2) 0.55, (2.5,3.5) 0.40, (3.5,0) 0.59, (3.5,1.5) 0.63, (3.5,2) 1.12 m.

The network localizes from the relative amplitudes of the channels: without them it is worse than guessing the
centre, while destroying the delays costs only 0.05-0.13 m.

## Same tests, checkpoint trained with noise (commit 684d348: dropout 0.2, weight decay 1e-2, noise p 0.5, window SNR -5..5 dB, best epoch 5)

| Input | Median | P90 | < 0.5 m |
|---|---|---|---|
| unchanged | 0.82 m | 1.35 m | 29 % |
| channels equalized (amplitudes removed) | 1.08 m | 2.16 m | 20 % |
| channels shifted +-40 samples (delays destroyed) | 0.85 m | 1.46 m | 21 % |

With noise the network depends less on the amplitudes (removing them costs 0.26 m instead of 1.07 m) but does not
start using the delays (destroying them still costs ~0.03 m), so it is simply worse: 0.82 m vs 0.59 m without noise.

## Band 850-2400 Hz + random gain per sensor +-15 dB (commit 23600dd, no noise, best epoch 63, val 0.56 m)

Band 850-2400 Hz alone (no gain, run not kept): val 0.83 m, worse than the reference 0.72 m.

| Input | Median | P90 | < 0.5 m |
|---|---|---|---|
| unchanged | **0.48 m** | 0.75 m | 60 % |
| channels equalized (amplitudes removed) | 0.50 m | 0.89 m | 47 % |
| channels shifted +-10 samples | 0.49 m | 0.79 m | 56 % |
| channels shifted +-40 samples (delays destroyed) | 0.50 m | 0.94 m | 51 % |
| channels shifted +-80 samples | 0.50 m | 0.94 m | 48 % |
| equalized AND shifted +-40 (amplitudes and delays removed) | 0.56 m | 1.04 m | 39 % |
| channels permuted (control) | 1.52 m | 3.00 m | 21 % |

Per position (unchanged): (0,3) 0.50, (0.5,0.5) 0.28, (1,0) 0.39, (1.5,2.5) 0.34, (2,0.5) 0.70, (2,2.5) 0.50,
(2.5,1) 0.31, (2.5,2) 0.49, (2.5,3.5) 0.29, (3.5,0) 0.34, (3.5,1.5) 0.80, (3.5,2) 0.60 m.

Best CNN so far (test 0.59 -> 0.48 m) and no longer dependent on the amplitudes, but it does NOT use the delays
either: with both removed it still gets 0.56 m. It uses the waveform shape of each channel. Check with kNN
(`knn_shape.py`, train -> test, features normalized per channel, no amplitude ratio, no timing): spectrum shape
(8 bands, 850-2400 Hz) 0.57 m, envelope decay after the channel's own peak (4 x 10 ms) 0.51 m, both 0.46 m, i.e.
the same as the CNN. Both change with the source-sensor distance (high frequencies attenuated, direct part vs
reverberation). Risk for footsteps: the spectrum and envelope of a step differ from those of the hammer.
`knn_gain.py`: kNN on the relative amplitudes with the same gain jitter on training (choice of gain_db_max).

## Does noise remove the shape cues before the delays? (`noise_vs_cues.py`, `noise_vs_cues.txt`)

Band-pass noise (850-2400 Hz) on training and test hits, SNR = strongest channel on the hit / noise, one scale for all
channels (as the loader). Shape = kNN on spectrum + envelope decay per channel; delays = AIC onsets + t(d) model.

| SNR on the hit | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| shape (kNN) median | 0.46 m | 0.57 m | 1.06 m | 1.44 m | 1.54 m |
| delays (t(d)) median | 0.30 m | 0.88 m | 1.75 m | 1.42 m | 1.30 m |

No: the delays are lost first. The far channels are ~20-25 dB below the strongest one, so at 20 dB their onset is
already under the noise, while the shape of the strong channels survives. Noise does not push the CNN towards delays
(same as the noise run in the 850-1250 band).

## Does a random spectral filter per channel change the delays? (`tilt_delay_check.py`, `tilt_delay_check.txt`)

20 training recordings, AIC onset delays (850-2400 Hz) before / after a random filter per channel.

| Filter per channel | delay change median / P90 | delays unchanged | change of the spectrum shape |
|---|---|---|---|
| zero-phase tilt +-3 dB/oct | 0 / 0.26 ms | 71 % | 1.4 dB |
| zero-phase tilt +-6 dB/oct | 0 / 0.52 ms | 51 % | 2.9 dB |
| zero-phase tilt +-10 dB/oct | 0.13 / 0.65 ms | 33 % | 4.5 dB |
| causal low-pass, random cutoff 1500-3000 Hz | 0.13 / 0.52 ms | 31 % | |

Yes: even a zero-phase filter (no group delay) changes the measured onset, because the onset depends on the waveform
shape. A tilt strong enough to hide the spectrum (several dB) moves the delays by up to ~0.5 ms (P90), more than their
repeatability (0.28 ms). Not a clean augmentation.
