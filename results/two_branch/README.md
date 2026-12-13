# Two-branch network: CNN on the raw signal + band energies (hammer, 2026-12-13)

`two_branch.py` (output `two_branch.txt`), then `paired.py` (needs `features.npz`, written by the first script, not kept).
CNN `hammer_x100` unchanged and frozen (128 features of the frame of the hit) + energy branch (8 bands x 4 nodes -> 32) + final layers
(160 -> 64 -> 2). Only the new part is trained, on real hits; 3 seeds, fixed epochs, 4 windows per hit. Median / P90:

| Network | Test (12 positions) | Validation (6) | 5-fold CV (77) |
|---|---|---|---|
| CNN `hammer_x100` as it is | 0.46 / 0.76 m | 0.53 / 0.85 m | 0.44 / 0.76 m |
| same new layers, no energies | 0.46 / 0.78 m | 0.53 / 0.85 m | 0.52 / 0.87 m |
| energies alone | 0.45 / 0.78 m | 0.70 / 0.94 m | 0.44 / 0.77 m |
| **two branches** | **0.39 / 0.68 m** | **0.46 / 0.79 m** | **0.38 / 0.71 m** |

Paired over the positions (mean difference of the median error, bootstrap 95 %):
- two branches vs the same layers without energies: -12 cm (-16 .. -8) in CV, so the energies do add information;
- two branches vs the CNN as it is: -3 cm (-7 .. +1) in CV, -4 cm (-13 .. +6) on the 18 val + test positions: not clear yet.

Limits: in the CV only the new part is refitted, the CNN was trained with hits of 59 of the 77 positions (moved elsewhere). The frame and
the onset of the hit come from the labels, not from the detector. Not tested: footsteps, training the two branches together.
