import json
import sys
import numpy as np

from itertools import combinations
from pathlib import Path
from scipy import signal
from scipy.io import wavfile

# Delays from the ONSET of every hit (AIC picker per channel), not from the correlation of the whole hit.
# 1. repeatability: spread of the delays of the hits at the same position (training set)
# 2. kNN fingerprinting on the delay vector (no propagation model), validation and test
# 3. grid search position + speed on the same delays (straight paths, one speed)

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
FS = 7680
PRE, POST = 300, 60             # AIC segment around the labelled peak [samples]
PAIRS = list(combinations(range(4), 2))
K_LIST = [1, 3, 5, 10]
GRID = np.arange(0.0, 4.0001, 0.02)
C_VEC = np.arange(600.0, 3001.0, 25.0)


def aic_onset(x: np.ndarray) -> float:
    """
    Onset index of a segment x (L,) with the AIC picker: minimum of k log var(x[:k]) + (L - k - 1) log var(x[k:]).
    """
    L = len(x)
    k = np.arange(10, L - 10)
    v1 = np.array([np.var(x[:i]) for i in k]) + 1e-20
    v2 = np.array([np.var(x[i:]) for i in k]) + 1e-20
    aic = k * np.log(v1) + (L - k - 1) * np.log(v2)
    return float(k[np.argmin(aic)])


def delays(split: str, band: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    d = ROOT / "data" / split / "hammer"
    data = json.load(open(d / "dataset.json"))
    sos = signal.butter(4, band, "bandpass", fs=FS, output="sos")
    D, P = [], []
    for rec in data["recordings"]:
        _, x = wavfile.read(d / rec["file"])
        y = signal.sosfiltfilt(sos, x.T.astype(np.float64), axis=1)
        for a in rec["arrivals"]:
            if(a - PRE < 0 or a + POST > y.shape[1]):
                continue
            t = np.array([aic_onset(y[ch, a - PRE:a + POST]) for ch in range(4)]) / FS     # (4,) [s]
            D.append([t[j] - t[i] for i, j in PAIRS])
            P.append(rec["source_pos"][:2])
    return np.array(D), np.array(P)                                            # (n, 6) [s], (n, 2)


def main() -> None:
    bands = [(100.0, 3500.0), (850.0, 2400.0), (850.0, 1250.0)]
    for band in bands:
        Dtr, Ptr = delays("training", band)
        # 1. repeatability: per position and pair, std over the hits; median of the per-position stds
        stds, means = [], {}
        for p in {tuple(q) for q in Ptr}:
            m = np.all(Ptr == p, axis=1)
            stds.append(np.std(Dtr[m], axis=0))
            means[p] = np.median(Dtr[m], axis=0)
        stds = np.array(stds) * 1e3
        # spread between positions, for comparison: std over positions of the per-position medians
        between = np.std(np.array(list(means.values())), axis=0) * 1e3
        print(f"== {band[0]:.0f}-{band[1]:.0f} Hz: delay spread at the same position median {np.median(stds):.3f} ms "
              f"(P90 {np.percentile(stds, 90):.3f}), between positions {np.median(between):.3f} ms", flush=True)
        S = np.array(json.load(open(ROOT / "data/training/hammer/dataset.json"))["sensor_pos"])[:, :2]
        gx, gy = np.meshgrid(GRID, GRID, indexing="ij")
        G = np.stack([gx.ravel(), gy.ravel()], axis=1)
        dist = np.linalg.norm(G[:, None] - S[None], axis=2)
        ddiff = np.stack([dist[:, j] - dist[:, i] for i, j in PAIRS], axis=1)  # (G, 6) [m]
        for split in ("validation", "test"):
            Dte, Pte = delays(split, band)
            dd = np.linalg.norm(Dte[:, None] - Dtr[None], axis=2)              # (n_test, n_train)
            order = np.argsort(dd, axis=1)
            out = []
            for k in K_LIST:
                idx = order[:, :k]
                w = 1 / (np.take_along_axis(dd, idx, axis=1) + 1e-5)
                est = (Ptr[idx] * w[..., None]).sum(axis=1) / w.sum(axis=1, keepdims=True)
                out.append(f"k={k}: {np.median(np.linalg.norm(est - Pte, axis=1)):.2f}")
            pred = ddiff[None] / C_VEC[:, None, None]                         # (C, G, 6)
            ci, gi = np.zeros(len(Dte), int), np.zeros(len(Dte), int)
            for n, tau in enumerate(Dte):
                res = ((pred - tau) ** 2).sum(axis=2)                          # (C, G)
                ci[n], gi[n] = np.unravel_index(np.argmin(res), res.shape)
            eg = np.linalg.norm(G[gi] - Pte, axis=1)
            print(f"   {split:<10} kNN median " + ", ".join(out) + f" | grid+speed median {np.median(eg):.2f} m, "
                  f"speed median {np.median(C_VEC[ci]):.0f} m/s (P10-P90 {np.percentile(C_VEC[ci], 10):.0f}-"
                  f"{np.percentile(C_VEC[ci], 90):.0f})", flush=True)


if(__name__ == "__main__"):
    main()
