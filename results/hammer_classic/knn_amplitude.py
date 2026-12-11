import json
import numpy as np

from pathlib import Path
from scipy import signal
from scipy.io import wavfile

# Fingerprinting on the relative amplitudes only: per hit, log RMS of every channel in the band minus their mean
# (4 numbers, no delay information). kNN with Euclidean distance, weighted mean of the training positions.

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
FS = 7680
PRE, POST = 230, 1000
K_LIST = [1, 3, 5, 10, 20]


def features(split: str, band: tuple[float, float], stat: str) -> tuple[np.ndarray, np.ndarray]:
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
            v = np.sqrt((cut ** 2).mean(axis=1)) if stat == "rms" else np.abs(cut).max(axis=1)     # (4,)
            f = np.log(v + 1e-12)
            F.append(f - f.mean())
            P.append(rec["source_pos"][:2])
    return np.array(F), np.array(P)


def main() -> None:
    for band in [(850.0, 1250.0), (350.0, 650.0)]:
        for stat in ("rms", "peak"):
            Ftr, Ptr = features("training", band, stat)
            for split in ("validation", "test"):
                Fte, Pte = features(split, band, stat)
                dist = np.linalg.norm(Fte[:, None] - Ftr[None], axis=2)       # (n_test, n_train)
                order = np.argsort(dist, axis=1)
                out = []
                for k in K_LIST:
                    idx = order[:, :k]
                    w = 1 / (np.take_along_axis(dist, idx, axis=1) + 1e-3)
                    est = (Ptr[idx] * w[..., None]).sum(axis=1) / w.sum(axis=1, keepdims=True)
                    e = np.linalg.norm(est - Pte, axis=1)
                    out.append(f"k={k}: {np.median(e):.2f}")
                print(f"{band[0]:.0f}-{band[1]:.0f} Hz {stat:<4} {split:<10} median " + ", ".join(out), flush=True)


if(__name__ == "__main__"):
    main()
