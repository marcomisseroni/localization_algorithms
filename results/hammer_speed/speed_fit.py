import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from itertools import combinations
from pathlib import Path
from scipy import signal
from scipy.io import wavfile

# Onset delays (AIC per channel) of all the hammer hits with known position (training + validation + test), and
# the speed that explains them: tau_ij = (d_j - d_i) / c  (+ optional constant offset per sensor).

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
OUT = ROOT / "results/hammer_speed"
FS = 7680
PRE, POST = 300, 60
PAIRS = list(combinations(range(4), 2))
BANDS = [(100.0, 3500.0), (850.0, 2400.0)]
NEAR_M = 1.5


def aic_onset(x: np.ndarray) -> int:
    """
    AIC onset with cumulative sums: k log var(x[:k]) + (L - k - 1) log var(x[k:]).
    """
    L = len(x)
    c1, c2 = np.cumsum(x), np.cumsum(x ** 2)
    k = np.arange(10, L - 10)
    m1 = c1[k - 1] / k
    v1 = c2[k - 1] / k - m1 ** 2
    n2 = L - k
    m2 = (c1[-1] - c1[k - 1]) / n2
    v2 = (c2[-1] - c2[k - 1]) / n2 - m2 ** 2
    aic = k * np.log(np.maximum(v1, 1e-20)) + (L - k - 1) * np.log(np.maximum(v2, 1e-20))
    return int(k[np.argmin(aic)])


def collect(band: tuple[float, float]) -> dict:
    sos = signal.butter(4, band, "bandpass", fs=FS, output="sos")
    tau, dd, pos, dist = [], [], [], []
    for split in ("training", "validation", "test"):
        d = ROOT / "data" / split / "hammer"
        data = json.load(open(d / "dataset.json"))
        S = np.array(data["sensor_pos"])[:, :2]
        for rec in data["recordings"]:
            _, x = wavfile.read(d / rec["file"])
            y = signal.sosfiltfilt(sos, x.T.astype(np.float64), axis=1)
            p = np.array(rec["source_pos"][:2])
            r = np.linalg.norm(S - p, axis=1)                                    # (4,) distance source - sensor
            for a in rec["arrivals"]:
                if(a - PRE < 0 or a + POST > y.shape[1]):
                    continue
                t = np.array([aic_onset(y[ch, a - PRE:a + POST]) for ch in range(4)]) / FS
                tau.append([t[j] - t[i] for i, j in PAIRS])
                dd.append([r[j] - r[i] for i, j in PAIRS])
                pos.append(p)
                dist.append(r)
    return {k: np.array(v) for k, v in dict(tau=tau, dd=dd, pos=pos, dist=dist).items()}


def fit(tau: np.ndarray, dd: np.ndarray, offsets: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Least squares on all the pairs: tau_ij = s * dd_ij (+ b_j - b_i, b_0 = 0). Returns c = 1 / s, offsets b (4,)
    and residuals (n, 6).
    """
    n = len(tau)
    cols = [dd.ravel()]
    if(offsets):
        for m in range(1, 4):
            col = np.zeros((n, len(PAIRS)))
            for q, (i, j) in enumerate(PAIRS):
                col[:, q] = (j == m) - (i == m)
            cols.append(col.ravel())
    A = np.stack(cols, axis=1)
    sol = np.linalg.lstsq(A, tau.ravel(), rcond=None)[0]
    b = np.concatenate(([0.0], sol[1:])) if offsets else np.zeros(4)
    res = (tau.ravel() - A @ sol).reshape(n, -1)
    return 1 / sol[0], b, res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, len(BANDS), figsize=(12, 5))
    for ax, band in zip(axs, BANDS):
        D = collect(band)
        tau, dd = D["tau"], D["dd"]
        name = f"{band[0]:.0f}-{band[1]:.0f} Hz"
        # repeatability at the same position
        sp = []
        for p in {tuple(q) for q in D["pos"]}:
            m = np.all(D["pos"] == p, axis=1)
            sp.append(np.std(tau[m], axis=0))
        sp = np.array(sp) * 1e3
        print(f"== {name}: {len(tau)} hits, delay spread at the same position median {np.median(sp):.3f} ms, "
              f"P90 {np.percentile(sp, 90):.3f} ms")
        for offsets in (False, True):
            c, b, res = fit(tau, dd, offsets)
            print(f"   one speed{' + offset per sensor' if offsets else ''}: c = {c:.0f} m/s, residual RMS "
                  f"{1e3 * np.sqrt(np.mean(res ** 2)):.3f} ms (= {c * np.sqrt(np.mean(res ** 2)):.2f} m of path), "
                  f"median |res| {1e3 * np.median(np.abs(res)):.3f} ms"
                  + (f", offsets {np.round(1e3 * b, 3)} ms" if offsets else ""))
        # speed per pair
        cp = [1 / np.linalg.lstsq(dd[:, q:q + 1], tau[:, q], rcond=None)[0][0] for q in range(len(PAIRS))]
        print("   speed per pair: " + ", ".join(f"S{i + 1}-S{j + 1} {v:.0f}" for (i, j), v in zip(PAIRS, cp)))
        # speed vs distance: hits far from all sensors vs with a near sensor
        far = D["dist"].min(axis=1) > NEAR_M
        for lab, m in (("nearest sensor > 1.5 m", far), ("nearest sensor < 1.5 m", ~far)):
            c, _, res = fit(tau[m], dd[m], False)
            print(f"   {lab}: {m.sum()} hits, c = {c:.0f} m/s, residual RMS {1e3 * np.sqrt(np.mean(res ** 2)):.3f} ms")
        c, _, _ = fit(tau, dd, False)
        ax.scatter(dd.ravel(), 1e3 * tau.ravel(), s=2, alpha=0.15, color="tab:blue", label="hits (all pairs)")
        xs = np.linspace(dd.min(), dd.max(), 2)
        ax.plot(xs, 1e3 * xs / c, color="tab:red", label=f"one speed fit: {c:.0f} m/s")
        ax.set_xlabel("Path difference d_j - d_i [m]")
        ax.set_ylabel("Measured onset delay t_j - t_i [ms]")
        ax.set_title(f"Hammer hits, onset delays, {name}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "delay_vs_path_difference.png", dpi=200)


if(__name__ == "__main__"):
    main()
