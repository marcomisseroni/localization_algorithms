import json
import sys
import tomllib
import numpy as np

from pathlib import Path

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
sys.path.insert(0, str(ROOT))
from core.data import Sample
from detection.raw import Raw
from localization.cnn_attention import CNNAttention
from executables.evaluate import run_sample

# What the CNN uses: the recording is changed before the band-pass filter (linear, so the change is the same after
# it), then localized as in evaluate.py (Raw detector + CNNAttention, checkpoint hammer.pt).
#   none       : unchanged
#   equal_amp  : every channel divided by its RMS in the band over the whole recording -> the relative amplitudes of
#                the hits disappear (all the hits of a recording are at the same position), the delays stay
#   shift_k    : every channel delayed by a random integer number of samples in [-k, k] (circular) -> the delays
#                change by up to 2k samples, the amplitudes stay; 3 draws per recording
#   perm       : channels permuted at random (amplitudes and delays both moved to the wrong sensors), control

TEST = ROOT / "data/test/hammer"
SEED = 0


def modify(x: np.ndarray, mode: str, rng: np.random.Generator, sos_band: tuple) -> np.ndarray:
    """
    x: (N, L) raw recording.
    """
    if(mode == "none"):
        return x
    if("+" in mode):                    # several changes in sequence, e.g. equal_amp+shift_40
        for m in mode.split("+"):
            x = modify(x, m, rng, sos_band)
        return x
    if(mode == "equal_amp"):
        from scipy import signal
        sos = signal.butter(sos_band[2], sos_band[:2], "bandpass", fs=7680, output="sos")
        rms = np.sqrt((signal.sosfiltfilt(sos, x, axis=1) ** 2).mean(axis=1, keepdims=True))      # (N, 1)
        return x / rms * rms.mean()
    if(mode.startswith("shift_")):
        k = int(mode.split("_")[1])
        return np.stack([np.roll(ch, int(s)) for ch, s in zip(x, rng.integers(-k, k + 1, size=x.shape[0]))])
    if(mode == "perm"):
        return x[rng.permutation(x.shape[0])]
    raise ValueError(mode)


def main() -> None:
    conf = tomllib.load(open(ROOT / "configs/default.toml", "rb"))
    band = conf["band"]
    data = json.load(open(TEST / "dataset.json"))
    modes = sys.argv[1:] if len(sys.argv) > 1 else ["none", "equal_amp", "shift_10", "shift_40", "perm"]
    for mode in modes:
        rng = np.random.default_rng(SEED)
        draws = 3 if "shift_" in mode or "perm" in mode else 1
        errs, per_pos = [], {}
        for _ in range(draws):
            for i in range(len(data["recordings"])):
                s = Sample(TEST / "dataset.json", i, band["low_cutoff"], band["high_cutoff"], band["filter_order"],
                           data=data)
                s.signals = modify(s.signals, mode, rng, (band["low_cutoff"], band["high_cutoff"], band["filter_order"]))
                loc = CNNAttention(sensor_pos=s.sensors_pos, fs=s.fs, c=s.c, room_dim=s.room_dim,
                                   pre_margin=conf["event"]["pre_margin"], low_cutoff=band["low_cutoff"],
                                   high_cutoff=band["high_cutoff"], **conf["localization"]["cnn_attention"],
                                   checkpoint_name="hammer")
                det = Raw(fs=s.fs, N=s.N, pre_margin=conf["event"]["pre_margin"], **conf["detection"]["raw"])
                est = run_sample(s, loc, det, conf["stream"]["hop"])
                if(est.shape[0] == 0):
                    continue
                e = np.linalg.norm(est - s.source_pos[:2], axis=1)
                errs.extend(e)
                per_pos.setdefault(tuple(s.source_pos[:2]), []).extend(e)
        errs = np.array(errs)
        print(f"{mode:<10} estimates {len(errs):4d}  median {np.median(errs):.2f} m  P90 {np.percentile(errs, 90):.2f} m  "
              f"<0.5 m {100 * np.mean(errs < 0.5):.0f} %", flush=True)
        if(mode == "none"):
            print("   per position: " + ", ".join(f"({p[0]:g},{p[1]:g}) {np.median(v):.2f}" for p, v in sorted(per_pos.items())))


if(__name__ == "__main__"):
    main()
