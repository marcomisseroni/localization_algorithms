import json
import sys
import numpy as np

from pathlib import Path
from scipy import signal
from scipy.io import wavfile

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
sys.path.insert(0, str(ROOT / "results/hammer_speed"))
from speed_fit import aic_onset, PAIRS

# Does a random zero-phase spectral tilt per channel change the onset delays? Tilt = gain (dB) linear in log2(f / 1400 Hz),
# slope uniform in [-S, S] dB/octave per channel, applied as a real gain on the FFT of the whole filtered window
# (zero phase). Compared with a causal 1st-order shelving-like IIR (butter high/low pass mix) as counter-example.
# Delay change = onset delays (AIC, 850-2400 Hz) after - before, and shape-kNN features before / after.

FS = 7680
BAND = (850.0, 2400.0)
SLOPES = [3.0, 6.0, 10.0]
SEED = 0


def tilt(y: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    """
    y (4, L) filtered, slopes (4,) dB/octave: zero-phase tilt per channel.
    """
    L = y.shape[1]
    f = np.fft.rfftfreq(L, 1 / FS)
    g_db = slopes[:, None] * np.log2(np.maximum(f, 50.0) / 1400.0)[None]    # (4, F)
    return np.fft.irfft(np.fft.rfft(y, axis=1) * 10 ** (g_db / 20), L, axis=1)


def causal(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Counter-example: causal 2nd-order low-pass at a random cutoff 1500-3000 Hz per channel.
    """
    out = []
    for ch in y:
        b, a = signal.butter(2, rng.uniform(1500, 3000), "low", fs=FS)
        out.append(signal.lfilter(b, a, ch))
    return np.array(out)


def main() -> None:
    sos = signal.butter(4, BAND, "bandpass", fs=FS, output="sos")
    rng = np.random.default_rng(SEED)
    d = ROOT / "data" / "training" / "hammer"
    data = json.load(open(d / "dataset.json"))
    res = {s: [] for s in SLOPES}
    res["causal"] = []
    tilt_db = {s: [] for s in SLOPES}
    for rec in data["recordings"][:20]:
        _, x = wavfile.read(d / rec["file"])
        y0 = signal.sosfiltfilt(sos, x.T.astype(np.float64), axis=1)
        for a in rec["arrivals"]:
            if(a - 1000 < 0 or a + 1000 > y0.shape[1]):
                continue
            y = y0[:, a - 1000:a + 1000]                                      # (4, 2000), peak at 1000
            t0 = np.array([aic_onset(y[c, 700:1060]) for c in range(4)])
            tau0 = np.array([t0[j] - t0[i] for i, j in PAIRS])
            for s in SLOPES:
                sl = rng.uniform(-s, s, 4)
                yt = tilt(y, sl)
                t1 = np.array([aic_onset(yt[c, 700:1060]) for c in range(4)])
                res[s].append(np.array([t1[j] - t1[i] for i, j in PAIRS]) - tau0)
                # change of the spectral shape: energy 850-1200 vs 1700-2400 Hz per channel, dB
                f = np.fft.rfftfreq(2000, 1 / FS)
                P0, P1 = np.abs(np.fft.rfft(y, axis=1)) ** 2, np.abs(np.fft.rfft(yt, axis=1)) ** 2
                lo, hi = (f > 850) & (f < 1200), (f > 1700) & (f < 2400)
                r0 = 10 * np.log10(P0[:, hi].sum(1) / P0[:, lo].sum(1))
                r1 = 10 * np.log10(P1[:, hi].sum(1) / P1[:, lo].sum(1))
                tilt_db[s].append(r1 - r0)
            yc = causal(y, rng)
            t1 = np.array([aic_onset(yc[c, 700:1060]) for c in range(4)])
            res["causal"].append(np.array([t1[j] - t1[i] for i, j in PAIRS]) - tau0)
    for k, v in res.items():
        v = np.abs(np.array(v)) / FS * 1e3
        name = f"zero-phase tilt +-{k:g} dB/oct" if k != "causal" else "causal low-pass 1500-3000 Hz"
        extra = ""
        if(k != "causal"):
            extra = f", high/low band ratio changed by median {np.median(np.abs(tilt_db[k])):.1f} dB"
        print(f"{name:<32}: |delay change| median {np.median(v):.3f} ms, P90 {np.percentile(v, 90):.3f} ms, "
              f"identical {100 * np.mean(v == 0):.0f} %{extra}")
    print("reference: repeatability of the delays at the same position ~0.28 ms")


if(__name__ == "__main__"):
    main()
