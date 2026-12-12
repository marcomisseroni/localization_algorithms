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
from floor_tests import calibrate, localize, hat_basis

# A wave does not change speed with the distance: is the steep t(d) below 1.5 m produced by the way the onset is
# measured? Same hits, different filter / picker:
#   zero-phase + AIC    : reference (floor_tests.py); the zero-phase filter rings also BEFORE the hit
#   causal + AIC        : no ringing before the hit, same filter delay on all the channels (cancels in the delays)
#   zero-phase/causal + AIC, equal SNR: noise added per channel so that all have the SNR of the weakest one
#   causal + threshold  : first sample where the envelope exceeds a fraction of the channel's own peak

FS = 7680
BAND = (850.0, 2400.0)
PRE, POST = 300, 60
FRACTIONS = (0.1, 0.3)
SEED = 0


def equal_snr(y: np.ndarray, noise: np.ndarray, b: int) -> np.ndarray:
    """
    y (4, L) filtered hit, noise (4, L) filtered unit noise, b = peak sample: noise added to the strong channels.
    """
    pk = np.abs(y[:, b - 60:b + 120]).max(axis=1)                                # (4,)
    bg = np.sqrt(np.mean(y[:, :b - 150] ** 2, axis=1))                          # (4,) background before the hit
    target = np.min(pk / bg)
    add = np.sqrt(np.maximum((pk / target) ** 2 - bg ** 2, 0))
    return y + add[:, None] * noise / np.sqrt(np.mean(noise ** 2, axis=1, keepdims=True))


def threshold(y: np.ndarray, frac: float) -> np.ndarray:
    e = np.abs(signal.hilbert(y, axis=1))
    return np.array([int(np.argmax(ch > frac * ch.max())) for ch in e])


def main() -> None:
    sos = signal.butter(4, BAND, "bandpass", fs=FS, output="sos")
    rng = np.random.default_rng(SEED)
    T, pos, dist, split, snr = {}, [], [], [], []
    for s in ("training", "validation", "test"):
        d = ROOT / "data" / s / "hammer"
        data = json.load(open(d / "dataset.json"))
        S = np.array(data["sensor_pos"])[:, :2]
        for rec in data["recordings"]:
            _, x = wavfile.read(d / rec["file"])
            x = x.T.astype(np.float64)
            ys = {"zero-phase": signal.sosfiltfilt(sos, x, axis=1), "causal": signal.sosfilt(sos, x, axis=1)}
            for a in rec["arrivals"]:
                if(a - 600 < 0 or a + 200 > x.shape[1]):
                    continue
                n = signal.sosfilt(sos, rng.standard_normal((4, 1800)), axis=1)[:, 1000:]
                for f, y in ys.items():
                    w = y[:, a - 600:a + 200]                                    # (4, 800), peak at 600
                    q = equal_snr(w, n, 600)
                    cut = slice(600 - PRE, 600 + POST)
                    T.setdefault(f"{f} + AIC", []).append([aic_onset(c) for c in w[:, cut]])
                    T.setdefault(f"{f} + AIC, equal SNR", []).append([aic_onset(c) for c in q[:, cut]])
                    for fr in FRACTIONS:
                        T.setdefault(f"{f} + threshold {fr:g}", []).append(threshold(w[:, 600 - 100:600 + 120], fr))
                w = ys["zero-phase"][:, a - 600:a + 200]
                snr.append(20 * np.log10(np.abs(w[:, 540:720]).max(1) / np.sqrt(np.mean(w[:, :450] ** 2, axis=1))))
                pos.append(rec["source_pos"][:2])
                dist.append(np.linalg.norm(S - np.array(rec["source_pos"][:2]), axis=1))
                split.append(s)
    pos, dist, split, snr = np.array(pos), np.array(dist), np.array(split), np.array(snr)
    tr, te = split == "training", split == "test"
    print("peak / background per channel [dB], median: " + ", ".join(
        f"{lo}-{hi} m {np.median(snr[(dist >= lo) & (dist < hi)]):.0f}" for lo, hi in ((0, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 6))))
    dd = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
    print("t(d) - t(2 m) [ms] fitted on training at d = " + " / ".join(f"{v:g}" for v in dd) + " m; at 1500 m/s: "
          + " / ".join(f"{(v - 2) / 1.5:+.2f}" for v in dd))
    for name, t in T.items():
        t = np.array(t) / FS
        tau = np.stack([t[:, j] - t[:, i] for i, j in PAIRS], axis=1)
        rep = 1e3 * np.median([np.std(tau[np.all(pos == p, axis=1)], axis=0) for p in np.unique(pos, axis=0)])
        one, cur = calibrate(tau[tr], pos[tr], S, False, False), calibrate(tau[tr], pos[tr], S, False, True)
        tt = hat_basis(dd) @ cur["w"]
        tt = 1e3 * (tt - tt[3])
        e1, e2 = (np.linalg.norm(localize(tau[te], S, m) - pos[te], axis=1) for m in (one, cur))
        print(f"{name:<32} t(d): " + " / ".join(f"{v:+.2f}" for v in tt) + f" | spread {rep:.2f} ms | one speed "
              f"{1 / one['w'][0]:5.0f} m/s: test {np.median(e1):.2f} (P90 {np.percentile(e1, 90):.2f}) m | t(d): test "
              f"{np.median(e2):.2f} (P90 {np.percentile(e2, 90):.2f}) m", flush=True)


if(__name__ == "__main__"):
    main()
