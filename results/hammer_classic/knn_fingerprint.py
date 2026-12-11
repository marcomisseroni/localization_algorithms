import json
import sys
import numpy as np

from itertools import combinations
from pathlib import Path
from scipy import signal
from scipy.io import wavfile

# Fingerprinting baseline: every test hit is compared with all the training hits, the position is the weighted mean
# of the positions of the K most similar training hits. Features: GCC-PHAT (or plain CC) of the 6 sensor pairs in
# +-MAX_LAG samples, every pair normalized to unit norm; similarity = cosine.

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
FS = 7680
PRE, POST = 230, 1000
MAX_LAG = 60
PAIRS = list(combinations(range(4), 2))
K_LIST = [1, 3, 5, 10, 20]


def features(split: str, band: tuple[float, float], weighting: str) -> tuple[np.ndarray, np.ndarray]:
    d = ROOT / "data" / split / "hammer"
    data = json.load(open(d / "dataset.json"))
    sos = signal.butter(4, band, "bandpass", fs=FS, output="sos")
    F, P = [], []
    for rec in data["recordings"]:
        _, x = wavfile.read(d / rec["file"])
        y = signal.sosfiltfilt(sos, x.T.astype(np.float64), axis=1)
        for a in rec["arrivals"]:
            if(a - PRE < 0 or a + POST > y.shape[1]):
                continue
            cut = y[:, a - PRE:a + POST]
            n = cut.shape[1]
            X = np.fft.rfft(cut, n=2 * n, axis=1)
            f = []
            for i, j in PAIRS:
                G = X[j] * np.conj(X[i])
                if(weighting == "phat"):
                    G = G / (np.abs(G) + 1e-12)
                cc = np.fft.irfft(G, n=2 * n)
                cc = np.concatenate((cc[-MAX_LAG:], cc[:MAX_LAG + 1]))
                f.append(cc / (np.linalg.norm(cc) + 1e-12))
            F.append(np.concatenate(f))
            P.append(rec["source_pos"][:2])
    F = np.array(F)
    return F / np.linalg.norm(F, axis=1, keepdims=True), np.array(P)          # (n, 6 * (2 MAX_LAG + 1)), (n, 2)


def main() -> None:
    bands = [(850.0, 1250.0), (850.0, 2400.0), (300.0, 3000.0)] if len(sys.argv) < 2 else [tuple(map(float, sys.argv[1:3]))]
    for band in bands:
        for weighting in ("cc", "phat"):
            Ftr, Ptr = features("training", band, weighting)
            for split in ("validation", "test"):
                Fte, Pte = features(split, band, weighting)
                sim = Fte @ Ftr.T                                              # (n_test, n_train) cosine
                order = np.argsort(-sim, axis=1)
                out = []
                for k in K_LIST:
                    idx = order[:, :k]                                         # (n_test, k)
                    w = np.maximum(np.take_along_axis(sim, idx, axis=1), 0) + 1e-9
                    est = (Ptr[idx] * w[..., None]).sum(axis=1) / w.sum(axis=1, keepdims=True)
                    e = np.linalg.norm(est - Pte, axis=1)
                    out.append(f"k={k}: {np.median(e):.2f}")
                print(f"{band[0]:.0f}-{band[1]:.0f} Hz {weighting:<4} {split:<10} median " + ", ".join(out), flush=True)


if(__name__ == "__main__"):
    main()
