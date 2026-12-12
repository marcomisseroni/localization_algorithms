import json
import sys
import numpy as np

from pathlib import Path
from scipy import signal
from scipy.io import wavfile

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
sys.path.insert(0, str(ROOT / "results/hammer_speed"))
sys.path.insert(0, str(ROOT / "results/floor_tests"))
from speed_fit import aic_onset, PAIRS
from floor_tests import calibrate, localize

# Does band-pass noise destroy the waveform-shape cues (spectrum, envelope decay per channel) faster than the onset
# delays? Same noise on training and test hits (as an augmentation would do), SNR on the hit = power of the strongest
# channel in the hit window / noise power, one noise scale for all the channels (as in the loader).
#   shape : kNN (k 10) on per-channel spectrum shape (8 bands) + envelope decay (4 x 10 ms), normalized per channel
#   delays: AIC onsets, 6 delays, t(d) model calibrated on training, grid search

FS = 7680
BAND = (850.0, 2400.0)
SNRS = [None, 20.0, 10.0, 5.0, 0.0]
EDGES = np.geomspace(850, 2400, 9)
SEED = 0


def features(x: np.ndarray, y: np.ndarray, a: int) -> np.ndarray:
    """
    Shape features of one hit: x raw (4, L), y filtered (4, L), a = labelled peak.
    """
    seg = x[:, a - 100:a + 600] * np.hanning(700)
    X = np.abs(np.fft.rfft(seg, 2048, axis=1)) ** 2
    f = np.fft.rfftfreq(2048, 1 / FS)
    B = np.stack([X[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in zip(EDGES[:-1], EDGES[1:])], 1)   # (4, 8)
    B = 10 * np.log10(B / B.sum(1, keepdims=True))
    e = np.abs(signal.hilbert(y[:, a - 100:a + 800], axis=1)) ** 2
    E = []
    for ch in range(4):
        k = int(np.argmax(e[ch]))
        sl = np.array([e[ch, k + i * 77:k + (i + 1) * 77].sum() for i in range(4)])
        E.append(10 * np.log10(sl / sl[0] + 1e-12))
    return np.concatenate([B.ravel(), np.ravel(E)])


def collect(snr_db: float | None) -> dict:
    sos = signal.butter(4, BAND, "bandpass", fs=FS, output="sos")
    rng = np.random.default_rng(SEED)
    D = {k: [] for k in ("F", "tau", "pos", "split")}
    for split in ("training", "validation", "test"):
        d = ROOT / "data" / split / "hammer"
        data = json.load(open(d / "dataset.json"))
        for rec in data["recordings"]:
            _, x0 = wavfile.read(d / rec["file"])
            x0 = x0.T.astype(np.float64)
            y0 = signal.sosfiltfilt(sos, x0, axis=1)
            for a in rec["arrivals"]:
                if(a - 300 < 0 or a + 800 > x0.shape[1]):
                    continue
                w = slice(a - 300, a + 800)
                x, y = x0[:, w].copy(), y0[:, w].copy()
                b = 300                                                      # peak inside the cut
                if(snr_db is not None):
                    n = signal.sosfiltfilt(sos, rng.standard_normal(x.shape), axis=1)
                    p_sig = np.max(np.mean(y[:, b - 100:b + 600] ** 2, axis=1))
                    n *= np.sqrt(p_sig / (np.mean(n ** 2) * 10 ** (snr_db / 10)))
                    x, y = x + n, y + n
                D["F"].append(features(x, y, b))
                t = np.array([aic_onset(y[ch, :360]) for ch in range(4)]) / FS
                D["tau"].append([t[j] - t[i] for i, j in PAIRS])
                D["pos"].append(rec["source_pos"][:2])
                D["split"].append(split)
    D = {k: np.array(v) for k, v in D.items()}
    D["S"] = np.array(data["sensor_pos"])[:, :2]
    return D


def main() -> None:
    for snr in SNRS:
        D = collect(snr)
        tr, te = D["split"] == "training", D["split"] == "test"
        F = (D["F"] - D["F"][tr].mean(0)) / D["F"][tr].std(0)
        err_shape = []
        for fv, p in zip(F[te], D["pos"][te]):
            k = np.argsort(((F[tr] - fv) ** 2).sum(1))[:10]
            err_shape.append(np.linalg.norm(D["pos"][tr][k].mean(0) - p))
        m = calibrate(D["tau"][tr], D["pos"][tr], D["S"], False, True)
        err_del = np.linalg.norm(localize(D["tau"][te], D["S"], m) - D["pos"][te], axis=1)
        lab = "clean" if snr is None else f"{snr:.0f} dB"
        print(f"SNR on hit {lab:>6}: shape kNN median {np.median(err_shape):.2f} m (P90 {np.percentile(err_shape, 90):.2f}) | "
              f"delays t(d) median {np.median(err_del):.2f} m (P90 {np.percentile(err_del, 90):.2f})", flush=True)
    print("always centre: 1.5 m")


if(__name__ == "__main__"):
    main()
