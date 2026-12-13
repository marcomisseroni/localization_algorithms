# Does the network trained on `hammer_x100` use the delays? (2026-12-13)

`ablation.py hammer_x100 hammer` (output in `ablation.txt`): hammer test set (350 real hits, 12 positions never used in training),
recordings changed before the band-pass filter, Raw detector + CNNAttention. Random changes: 3 draws per recording.
Median error; `hammer` = previous network (real hits + random gain, no moved hits).

| Input | `hammer_x100` | `hammer` |
|---|---|---|
| unchanged | 0.48 m | 0.48 m |
| channels equalized (amplitudes removed) | 0.55 m | 0.50 m |
| channels shifted +-10 samples | 0.98 m | 0.49 m |
| channels shifted +-40 samples (delays destroyed) | 1.73 m | 0.50 m |
| delays of a random position q, error vs the true position p | 1.62 m | 0.50 m |
| delays of a random position q, error vs q | **0.41 m** | 1.64 m |
| always the centre, vs p / vs q | 1.50 / 1.59 m | |

`hammer_x100` follows the delays (it answers q), the previous network ignores them (it answers p), with the same error
on the unchanged test set. In the last test the delays are added with the model of the training (one speed, 1593 m/s).
