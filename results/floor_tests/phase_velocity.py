import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from itertools import combinations
from pathlib import Path
from scipy.io import wavfile

# Phase velocity per frequency from the cross-spectra of sensor pairs, only pairs with both sensors >= MIN_DIST from
# the hit. For every frequency f and trial speed c: coherence of sum over all hits / pairs of
# X_ij(f) exp(+i 2 pi f (d_j - d_i) / c), normalized by sum |X_ij(f)|. The true speed aligns all the phases (-> 1).

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
OUT = ROOT / "results/floor_tests"
FS = 7680
PRE, POST = 40, 30                      # short window around the labelled hit peak [samples] (longer: reflections, lower coherence)
NFFT = 1024
MIN_DIST = 2.0
SPEEDS = np.arange(150.0, 4000.0, 10.0)
FMIN, FMAX = 200.0, 3200.0
PAIRS = list(combinations(range(4), 2))


def collect() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cross-spectra (n, F) and path differences (n,) of the valid pairs.
    """
    win = np.hanning(PRE + POST)
    X, dd = [], []
    for split in ("training", "validation", "test"):
        d = ROOT / "data" / split / "hammer"
        data = json.load(open(d / "dataset.json"))
        S = np.array(data["sensor_pos"])[:, :2]
        for rec in data["recordings"]:
            _, x = wavfile.read(d / rec["file"])
            x = x.T.astype(np.float64)                                           # (4, N)
            r = np.linalg.norm(S - np.array(rec["source_pos"][:2]), axis=1)    # (4,)
            for a in rec["arrivals"]:
                if(a - PRE < 0 or a + POST > x.shape[1]):
                    continue
                seg = x[:, a - PRE:a + POST]
                Y = np.fft.rfft((seg - seg.mean(axis=1, keepdims=True)) * win, NFFT, axis=1)   # (4, F)
                for i, j in PAIRS:
                    if(r[i] >= MIN_DIST and r[j] >= MIN_DIST and abs(r[j] - r[i]) > 0.2):
                        X.append(Y[j] * np.conj(Y[i]))       # phase = -2 pi f (t_j - t_i)
                        dd.append(r[j] - r[i])
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    return np.array(X), np.array(dd), f


def main() -> None:
    X, dd, f = collect()
    print(f"{len(dd)} pairs with both sensors >= {MIN_DIST} m, |d_j - d_i| {np.abs(dd).min():.2f}-{np.abs(dd).max():.2f} m")
    k = (f >= FMIN) & (f <= FMAX)
    f, X = f[k], X[:, k]
    Xn = X / np.maximum(np.abs(X), 1e-30)                                         # phase only, each hit counts 1
    C = np.zeros((len(SPEEDS), len(f)))
    for s, c in enumerate(SPEEDS):
        C[s] = np.abs(np.mean(Xn * np.exp(2j * np.pi * f[None] * dd[:, None] / c), axis=0))
    best = SPEEDS[np.argmax(C, axis=0)]
    peak = C.max(axis=0)
    for fq in (300, 400, 500, 600, 800, 1000, 1250, 1500, 2000, 2500, 3000):
        q = np.argmin(np.abs(f - fq))
        print(f"   {f[q]:6.0f} Hz: phase speed {best[q]:5.0f} m/s, coherence {peak[q]:.2f}")
    good = peak > 0.3
    if(good.sum() > 3):
        sl = np.polyfit(np.log(f[good]), np.log(best[good]), 1)[0]
        print(f"   fit on coherence > 0.3: c ~ f^{sl:.2f} (bending waves in a thin plate: f^0.5)")
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.pcolormesh(f, SPEEDS, C, shading="auto", cmap="viridis", vmin=0, vmax=max(0.5, C.max()))
    ax.plot(f[good], best[good], "r.", ms=4, label="max coherence (coherence > 0.3)")
    q = np.argmin(np.abs(f - 1000))
    ref = best[q] * np.sqrt(f / f[q])
    ax.plot(f, ref, "w--", lw=1, label=r"$\propto\sqrt{f}$ through 1 kHz")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Trial phase speed [m/s]")
    ax.set_title(f"Hammer hits, phase coherence over sensor pairs at >= {MIN_DIST:.0f} m ({len(dd)} pairs)")
    fig.colorbar(im, ax=ax, label="Phase coherence")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "phase_velocity.png", dpi=200)


if(__name__ == "__main__"):
    main()
