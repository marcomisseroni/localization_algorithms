# Why the training gets stuck on the centre (2026-12-13, `loss_test.py`, outputs in `test*.txt`)

Trainings of `hammer_x100_cdist` on ws (seeds 0 and 1): loss flat at 0.307 = always answering the centre. Reproduced here with the network of the
project unchanged, real training hits moved to a random q on the GPU, gain +-15 dB, batch 128, lr 1e-3 (1134 steps = one epoch of x100).

| Loss | Speed | Seeds | After 4000 steps: mean estimated distance | Validation (real hits) |
|---|---|---|---|---|
| current (`training/train.py`) | U(1400, 1800) | 0 | 0.00 m | 2.06 m (stuck) |
| current | constant 1593 | 0, 1 | 0.00 m | 2.06, 2.06 m (stuck) |
| current + 0.2 * squared error on (dx, dy) | U(1400, 1800) | 0, 1 | 0.88, 1.28 m | 1.15, 0.73 m |
| separate squared errors on (dx, dy) and on d | U(1400, 1800) | 0, 1 | 1.53 m | 0.71, 0.81 m |

True mean distance 1.53 m. Cause: the current loss uses the position d * (dx, dy) / |(dx, dy)|. Before the direction is learned the best
answer is d = 0, and with d = 0 the direction has no gradient. The speed distribution is not the cause: it also happens with one speed.
`hammer_x100` left this state on ws for a reason not determined (same loss).

Separate loss, 20000 steps (~18 epochs of x100), constant lr: validation 0.79 / 0.69 / 0.77 / 0.62 / 0.65 m every 4000 steps, train loss still
falling. The fix removes the block; whether it ends below the 0.56 m of `hammer_x100` is not known.

## Why it did not happen before (`why_now.py`, `why_now.txt`)
Same network, same current loss, constant speed, 2 seeds. Estimated distance / direction error (90 deg = random):

| Data | after 150 steps | 300 | 450 | 1500 |
|---|---|---|---|---|
| real hits, not moved | 0.61, 0.79 m / 61, 49 deg | 0.99, 1.44 m / 36, 17 deg | 1.48, 1.48 m / 15, 15 deg | 1.59, 1.59 m / 8, 9 deg |
| hits moved to a random q | 0.11, 0.11 m / 90, 89 deg | 0.01, 0.01 m / 90, 90 deg | 0.01 m / 90, 91 deg | 0.01 m / 89, 90 deg |

With the real hits the direction is learned (waveforms, training positions) before the distance reaches 0. With the moved hits it needs the
delays, is learned later, and the distance collapses first. Run A (val 1.99 m) had the same data and the same final state. The variants at 2.06 m in
`results/shift_diagnosis/` ended in the same state, so "the first block is too coarse" was not proven by them.

## Position (x, y) as direct output (`loss_test.py 10000 xy 2 cdist`, `test4.txt`)
Same network and same objective as the current loss (Euclidean error of the position), but outputs 1 and 2 are read as (x, y): no product, no block.
Constant lr, validation on real hits; seed 1 stopped after step 8000 by the time limit.

| Step | 2000 | 4000 | 6000 | 8000 | 10000 |
|---|---|---|---|---|---|
| val, seed 0 | 1.30 m | 0.83 m | 0.77 m | 0.55 m | 0.64 m |
| val, seed 1 | 1.43 m | 0.66 m | 0.66 m | 0.69 m | - |
| position loss on training, seed 0 / 1 | 0.247 / 0.238 | 0.172 / 0.160 | 0.155 / 0.145 | 0.145 / 0.137 | 0.139 / - |

Separate loss at step 8000 (seed 0): training 0.160, val 0.69 m. The training error (same metric) is lower with (x, y); validation has 6 positions and
fluctuates by ~0.1 m, so it does not tell the two apart.

The project now uses the (x, y) output. `new_output_check.py` (`new_output_check.txt`) trains the changed code on moved hits. `loss_test.py` with the
losses above, `why_now.py` and the scripts of `results/shift_diagnosis/` use the old output and loss: run them at commit ad9d688.
After 4000 steps (3.5 epochs of x100), seeds 0 / 1: training loss 0.222 / 0.223, val 1.73 / 1.84 m: no block (0.307), but slower than the run above
(0.172 / 0.160, val 0.83 / 0.66 m). Loss and gradients are the same as the variant tested above (difference < 1e-8), so the gap comes from
the random start (the last layer has 3 outputs instead of 4). Not run longer here.
