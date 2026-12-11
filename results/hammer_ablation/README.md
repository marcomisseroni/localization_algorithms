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
