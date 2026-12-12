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
from floor_tests import calibrate, localize, predict, variogram

# Local residual of the delays and localization, zero-phase vs causal band-pass, one speed vs t(d), fitted on training.

FS = 7680
BAND = (850.0, 2400.0)


def main() -> None:
    sos = signal.butter(4, BAND, "bandpass", fs=FS, output="sos")
    for name, filt in (("zero-phase", signal.sosfiltfilt), ("causal", signal.sosfilt)):
        tau, pos, split, dist = [], [], [], []
        for s in ("training", "validation", "test"):
            d = ROOT / "data" / s / "hammer"
            data = json.load(open(d / "dataset.json"))
            S = np.array(data["sensor_pos"])[:, :2]
            for rec in data["recordings"]:
                _, x = wavfile.read(d / rec["file"])
                y = filt(sos, x.T.astype(np.float64), axis=1)
                for a in rec["arrivals"]:
                    if(a - 300 < 0 or a + 60 > y.shape[1]):
                        continue
                    t = np.array([aic_onset(c) for c in y[:, a - 300:a + 60]]) / FS
                    tau.append([t[j] - t[i] for i, j in PAIRS])
                    pos.append(rec["source_pos"][:2])
                    split.append(s)
                    dist.append(np.linalg.norm(S - np.array(rec["source_pos"][:2]), axis=1).min())
        tau, pos, split, dist = np.array(tau), np.array(pos), np.array(split), np.array(dist)
        tr = split == "training"
        for lab, curve, sel in (("one speed", False, tr), ("one speed, far hits", False, tr & (dist > 1.5)),
                                ("t(d)", True, tr)):
            m = calibrate(tau[sel], pos[sel], S, False, curve)
            res = tau - predict(pos, S, m)
            vg, rms = variogram(res, pos)
            P = np.unique(pos, axis=0)
            R = np.array([res[np.all(pos == p, axis=1)].mean(axis=0) for p in P]) * 1e3
            c = "" if curve else f" {1 / m['w'][0]:.0f} m/s"
            out = []
            for s in ("validation", "test"):
                k = split == s
                e = np.linalg.norm(localize(tau[k], S, m) - pos[k], axis=1)
                out.append(f"{s} {np.median(e):.2f} / {np.percentile(e, 90):.2f} m, <0.5 m {100 * np.mean(e < 0.5):.0f} %")
            print(f"{name:<10} {lab + c:<30} mean residual per position: RMS {rms:.2f} ms, median |.| "
                  f"{np.median(np.abs(R)):.2f} ms, neighbours 0.5/1/2/3-6 m " + " / ".join(f"{v:.2f}" for v in vg)
                  + " ms | " + " | ".join(out), flush=True)


if(__name__ == "__main__"):
    main()
