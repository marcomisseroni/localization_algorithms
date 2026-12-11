import json
import sys
import numpy as np

from itertools import combinations
from pathlib import Path
from scipy import signal
from scipy.io import wavfile

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
FS = 7680
PRE, POST = 230, 1000           # cut around the labelled peak [samples]
MAX_LAG = 60                    # [samples] > 5.66 m / 800 m/s * FS
GRID = np.arange(0.0, 4.0001, 0.02)
C_VEC = np.arange(800.0, 2001.0, 25.0)
PAIRS = list(combinations(range(4), 2))


def tdoa(cut: np.ndarray, weighting: str) -> np.ndarray:
    """
    Delay t_j - t_i [s] of every pair (i, j) from the peak of the cross-correlation, parabolic sub-sample peak.
    """
    out = []
    n = cut.shape[1]
    X = np.fft.rfft(cut, n=2 * n, axis=1)
    for i, j in PAIRS:
        G = X[j] * np.conj(X[i])
        if(weighting == "phat"):
            G = G / (np.abs(G) + 1e-12)
        cc = np.fft.irfft(G, n=2 * n)
        cc = np.concatenate((cc[-MAX_LAG:], cc[:MAX_LAG + 1]))                 # lags -MAX_LAG..MAX_LAG
        k = int(np.argmax(cc))
        d = 0.0
        if(0 < k < len(cc) - 1):
            a, b, c = cc[k - 1], cc[k], cc[k + 1]
            d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        out.append((k - MAX_LAG + d) / FS)
    return np.array(out)                                                       # (6,)


def main() -> None:
    for split in ("test",):
        d = ROOT / "data" / split / "hammer"
        data = json.load(open(d / "dataset.json"))
        S = np.array(data["sensor_pos"])[:, :2]
        gx, gy = np.meshgrid(GRID, GRID, indexing="ij")
        P = np.stack([gx.ravel(), gy.ravel()], axis=1)                         # (G, 2)
        dist = np.linalg.norm(P[:, None, :] - S[None], axis=2)                 # (G, 4)
        ddiff = np.stack([dist[:, j] - dist[:, i] for i, j in PAIRS], axis=1)  # (G, 6) [m]
        band = {"low_cutoff": float(sys.argv[1]), "high_cutoff": float(sys.argv[2]), "filter_order": 4}
        sos = signal.butter(band["filter_order"], [band["low_cutoff"], band["high_cutoff"]], "bandpass", fs=FS,
                            output="sos")
        for weighting in ("cc", "phat"):
            errs, cs, per_pos = [], [], {}
            for rec in data["recordings"]:
                _, x = wavfile.read(d / rec["file"])
                y = signal.sosfiltfilt(sos, x.T.astype(np.float64), axis=1)
                true = np.array(rec["source_pos"][:2])
                for a in rec["arrivals"]:
                    if(a - PRE < 0 or a + POST > y.shape[1]):
                        continue
                    tau = tdoa(y[:, a - PRE:a + POST], weighting)              # (6,)
                    # for every speed: residual of every grid point, keep the best (position, speed)
                    res = ((ddiff[None] / C_VEC[:, None, None] - tau[None, None]) ** 2).sum(axis=2)    # (C, G)
                    ci, gi = np.unravel_index(np.argmin(res), res.shape)
                    e = float(np.linalg.norm(P[gi] - true))
                    errs.append(e)
                    cs.append(C_VEC[ci])
                    per_pos.setdefault(tuple(true), []).append(e)
            errs = np.array(errs)
            print(f"[{weighting}] {len(errs)} hits: median {np.median(errs):.2f} m, P90 {np.percentile(errs, 90):.2f} m, "
                  f"<0.5 m {100 * np.mean(errs < 0.5):.0f} %, speed median {np.median(cs):.0f} m/s "
                  f"(P10-P90 {np.percentile(cs, 10):.0f}-{np.percentile(cs, 90):.0f})")
            print("   per position: " + ", ".join(f"{p}: {np.median(v):.2f}" for p, v in sorted(per_pos.items())))


if(__name__ == "__main__"):
    main()
