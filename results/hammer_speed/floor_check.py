import json
import sys
import numpy as np

from itertools import combinations
from pathlib import Path

sys.path.insert(0, "/tmp/claude-1000/s/005422912884/scratchpad")
from speed_fit import collect, fit, PAIRS

# Is the misfit of the one-speed model a property of every single point (floor behaves differently everywhere) or a
# smooth effect (measurement or regular physics, modelable)? And how well does a physical model calibrated on the
# training positions only localize the test positions from the delays?

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
BAND = (850.0, 2400.0)
GRID = np.arange(0.0, 4.0001, 0.02)
NEAR_M = 1.5


def split_positions() -> dict:
    out = {}
    for s in ("training", "validation", "test"):
        for r in json.load(open(ROOT / "data" / s / "hammer" / "dataset.json"))["recordings"]:
            out[tuple(r["source_pos"][:2])] = s
    return out


def locate(tau: np.ndarray, c: float, S: np.ndarray, use: np.ndarray) -> np.ndarray:
    """
    Grid search of the position that best explains the delays of the pairs in use (bool (6,)), speed c fixed.
    """
    gx, gy = np.meshgrid(GRID, GRID, indexing="ij")
    G = np.stack([gx.ravel(), gy.ravel()], axis=1)
    d = np.linalg.norm(G[:, None] - S[None], axis=2)
    pred = np.stack([d[:, j] - d[:, i] for i, j in PAIRS], axis=1) / c        # (G, 6)
    res = ((pred[:, use] - tau[use]) ** 2).sum(axis=1)
    return G[np.argmin(res)]


def main() -> None:
    D = collect(BAND)
    tau, dd, pos, dist = D["tau"], D["dd"], D["pos"], D["dist"]
    S = np.array(json.load(open(ROOT / "data/training/hammer/dataset.json"))["sensor_pos"])[:, :2]
    c, _, res = fit(tau, dd, False)
    # 1. spatial structure of the misfit: mean residual vector (6 pairs) per position
    P = sorted({tuple(p) for p in pos})
    R = np.array([res[np.all(pos == p, axis=1)].mean(axis=0) for p in P]) * 1e3    # (n_pos, 6) [ms]
    Pa = np.array(P)
    dpos = np.linalg.norm(Pa[:, None] - Pa[None], axis=2)
    diff = np.linalg.norm(R[:, None] - R[None], axis=2) / np.sqrt(6)          # RMS difference per pair [ms]
    iu = np.triu_indices(len(P), 1)
    print(f"one speed {c:.0f} m/s on all hits, {len(P)} positions; mean residual per position: RMS "
          f"{np.sqrt(np.mean(R ** 2)):.3f} ms")
    for lo, hi in ((0.4, 0.6), (0.6, 0.8), (0.9, 1.2), (1.9, 2.1), (2.9, 6)):
        m = (dpos[iu] > lo) & (dpos[iu] < hi)
        print(f"   positions {lo}-{hi} m apart: RMS difference of their residuals {np.median(diff[iu][m]):.3f} ms "
              f"({m.sum()} pairs)")
    # 2. physical model calibrated on training positions only, localization of validation / test positions
    sp = split_positions()
    split = np.array([sp[tuple(p)] for p in pos])
    tr = split == "training"
    near = dist.min(axis=1) < NEAR_M
    c_all, _, _ = fit(tau[tr], dd[tr], False)
    c_far, _, _ = fit(tau[tr & ~near], dd[tr & ~near], False)
    print(f"speed fitted on training only: all hits {c_all:.0f} m/s, hits far from every sensor {c_far:.0f} m/s")
    for name in ("validation", "test"):
        m = np.where(split == name)[0]
        for lab, cc, drop_loudest in (("all 6 pairs, c all", c_all, False), ("all 6 pairs, c far", c_far, False),
                                      ("without the nearest sensor, c far", c_far, True)):
            errs = []
            for n in m:
                use = np.ones(6, bool)
                if(drop_loudest):
                    k = int(np.argmin(dist[n]))       # nearest sensor = the loudest one, known without the position
                    use = np.array([k not in pr for pr in PAIRS])
                errs.append(np.linalg.norm(locate(tau[n], cc, S, use) - pos[n]))
            errs = np.array(errs)
            print(f"   {name:<10} {lab:<34}: median {np.median(errs):.2f} m, P90 {np.percentile(errs, 90):.2f} m, "
                  f"<0.5 m {100 * np.mean(errs < 0.5):.0f} %")


if(__name__ == "__main__"):
    main()
