import json
import sys
import numpy as np
import torch

from pathlib import Path
from scipy import signal
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "results/hammer_speed"), str(ROOT / "results/floor_tests")]
from speed_fit import aic_onset, PAIRS
from floor_tests import calibrate, localize

# Does the energy per band and node localize the hammer hits? 5-fold cross validation by position (77 positions).
# Features: log energy per band and node minus the mean over the 4 nodes (band by band), so the source spectrum cancels.
# Small MLP, ensemble of 3 seeds, fixed epochs (no selection on the test fold). Delays = causal AIC onsets, 850-2400 Hz.

FS = 7680
EDGES = np.geomspace(150.0, 3400.0, 9)      # 8 bands
WINDOWS = {"10 ms": (-15, 62), "60 ms": (-15, 446)}     # [samples] around the first onset of the 4 nodes
FOLDS, SEEDS, EPOCHS = 5, 3, 300


def collect() -> dict:
    sos_b = [signal.butter(4, (a, b), "bandpass", fs=FS, output="sos") for a, b in zip(EDGES[:-1], EDGES[1:])]
    sos_d = signal.butter(4, (850, 2400), "bandpass", fs=FS, output="sos")
    out = {k: [] for k in (*WINDOWS, "tau", "pos")}
    for split in ("training", "validation", "test"):
        d = ROOT / "data" / split / "hammer"
        data = json.load(open(d / "dataset.json"))
        for rec in data["recordings"]:
            x = wavfile.read(d / rec["file"])[1].T.astype(np.float64)
            x -= x.mean(axis=1, keepdims=True)
            yb = np.stack([signal.sosfilt(s, x, axis=1) for s in sos_b])        # (K, 4, L)
            yd = signal.sosfilt(sos_d, x, axis=1)                               # (4, L)
            for a in rec["arrivals"]:
                if(a - 300 < 0 or a + 600 > x.shape[1]):
                    continue
                on = np.array([aic_onset(c) for c in yd[:, a - 300:a + 60]])    # (4,)
                o = a - 300 + int(on.min())
                for n, (lo, hi) in WINDOWS.items():
                    e = np.log10(np.mean(yb[:, :, max(o + lo, 0):o + hi] ** 2, axis=2) + 1e-20)     # (K, 4)
                    out[n].append((e - e.mean(axis=1, keepdims=True)).ravel())
                out["tau"].append([(on[j] - on[i]) / FS for i, j in PAIRS])
                out["pos"].append(rec["source_pos"][:2])
    out = {k: np.array(v) for k, v in out.items()}
    out["S"] = np.array(data["sensor_pos"])[:, :2]
    return out


def mlp(X: np.ndarray, Y: np.ndarray, Xt: np.ndarray) -> np.ndarray:
    """
    Mean prediction (n, 2) of SEEDS small MLPs trained on X, Y.
    """
    m, s = X.mean(axis=0), X.std(axis=0) + 1e-9
    A, B, C = (torch.tensor(v, dtype=torch.float32) for v in ((X - m) / s, (Y - 2) / 2, (Xt - m) / s))
    out = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 64), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                                  torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
        for _ in range(EPOCHS):
            for idx in torch.randperm(len(A)).split(256):
                opt.zero_grad()
                torch.linalg.norm(net(A[idx] + 0.1 * torch.randn_like(A[idx])) - B[idx], dim=1).mean().backward()
                opt.step()
        net.eval()
        out.append(net(C).detach().numpy() * 2 + 2)
    return np.mean(out, axis=0)


def main() -> None:
    D = collect()
    P = np.unique(D["pos"], axis=0)
    fold_of = np.random.default_rng(0).permutation(len(P)) % FOLDS
    fold = np.array([fold_of[np.all(P == p, axis=1).argmax()] for p in D["pos"]])
    tau_ms = D["tau"] * 1e3
    rms = D["60 ms"].reshape(-1, 8, 4).mean(axis=1)                             # no band information: 4 relative levels
    sets = {"level only (mean of the bands), 60 ms": rms, "energy per band, 10 ms": D["10 ms"], "energy per band, 60 ms": D["60 ms"],
            "delays, MLP": tau_ms, "delays + energy 10 ms, MLP": np.hstack([tau_ms, D["10 ms"]]),
            "delays + energy 60 ms, MLP": np.hstack([tau_ms, D["60 ms"]])}
    est = {n: np.zeros((len(fold), 2)) for n in (*sets, "delays + one speed, grid")}
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        est["delays + one speed, grid"][te] = localize(D["tau"][te], D["S"], calibrate(D["tau"][tr], D["pos"][tr], D["S"], False, False))
        for n, X in sets.items():
            est[n][te] = mlp(X[tr], D["pos"][tr], X[te])
    for n in ("energy per band, 10 ms", "energy per band, 60 ms"):
        est[f"mean of grid and {n}"] = (est["delays + one speed, grid"] + est[n]) / 2
    est["always the centre"] = np.full((len(fold), 2), 2.0)
    print(f"{len(fold)} hits, {len(P)} positions, {FOLDS} folds by position")
    ix = [np.all(D["pos"] == p, axis=1) for p in P]
    for n, v in est.items():
        e = np.linalg.norm(v - D["pos"], axis=1)
        pp = np.array([np.median(e[k]) for k in ix])
        b = [np.median(np.random.default_rng(i).choice(pp, len(pp))) for i in range(1000)]
        print(f"{n:<42} median {np.median(e):.2f} m  P90 {np.percentile(e, 90):.2f} m  <0.5 m {100 * np.mean(e < 0.5):3.0f} %  "
              f"| per position {np.median(pp):.2f} (95 % {np.percentile(b, 2.5):.2f}-{np.percentile(b, 97.5):.2f})")


if(__name__ == "__main__"):
    main()
