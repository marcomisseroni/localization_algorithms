import json
import shutil
import tomllib
import numpy as np

from pathlib import Path
from scipy import signal
from scipy.io import wavfile

# Training, validation and test datasets of the CnnAttention network from the measured recordings of the hammer hits
# (data/measured/nn_test_hammer, 4 x 4 m square). For now no augmentation: the recordings are split BY SOURCE
# POSITION (hits at the same position are nearly identical, so splitting by hit would give an optimistic test),
# the hits of every recording are detected and their samples written as "arrivals" in dataset.json (the labels
# read by training/loader.py in place of pool.json), and the WAVs are copied unchanged.

ROOT = Path(__file__).parent.parent
SOURCE_DIR = ROOT / "data" / "measured" / "nn_test_hammer"
DEFAULT_CONF_PATH = ROOT / "configs" / "default.toml"
CONFIGURATION = "hammer2"       # output: data/{training,validation,test}/<CONFIGURATION>/
SPLIT_DIRS = {"training": ROOT / "data" / "training",
              "validation": ROOT / "data" / "validation",
              "test": ROOT / "data" / "test"}
N_TEST = 24                     # source positions of the test split (155 positions with the recordings of 12/15)
N_VAL = 12                      # source positions of the validation split, all the others go to training
SEED = 1                        # seed of the random split of the positions
HIT_THRESHOLD = 10.0            # a hit is a peak of the envelope above HIT_THRESHOLD x its median (the noise level)
MIN_HIT_GAP_S = 0.3             # [s] minimum distance between two hits (the hammer hits are ~0.6-1.1 s apart)


def hit_arrivals(x: np.ndarray, fs: int, sos: np.ndarray) -> np.ndarray:
    """
    Sample index of every hit of a recording x (N, L): peaks of the sum over the sensors of the envelopes of the
    band-pass filtered channels. The filter is zero phase (sosfiltfilt), so the peak is not delayed: the label is
    the peak of the hit, as in the simulation (onset_s + STEP_PEAK_S of pool.json). The envelopes are summed
    instead of the signals because the hit reaches the sensors with different delays (up to ~5 ms, several periods
    at ~1 kHz), so the signals could cancel each other.
    """
    y = signal.sosfiltfilt(sos, x, axis=1)                                     # (N, L)
    env = np.abs(signal.hilbert(y, axis=1)).sum(axis=0)                        # (L,)
    peaks, _ = signal.find_peaks(env, height=HIT_THRESHOLD * np.median(env), distance=round(MIN_HIT_GAP_S * fs))
    return peaks.astype(np.int64)                                              # (n_hits,)


def split_positions(recordings: list[dict]) -> dict[tuple, str]:
    """
    Random split of the distinct source positions (x, y) in test, validation and training, with SEED.
    All the recordings of the same position end up in the same split.
    """
    positions = sorted({tuple(rec["source_pos"][:2]) for rec in recordings})
    if(len(positions) <= N_TEST + N_VAL):
        raise ValueError(f"{len(positions)} positions, not enough for {N_TEST} test and {N_VAL} validation positions")
    order = np.random.default_rng(SEED).permutation(len(positions))
    split = {}
    for k, i in enumerate(order):
        split[positions[i]] = "test" if k < N_TEST else "validation" if k < N_TEST + N_VAL else "training"
    return split


def main() -> None:
    with open(DEFAULT_CONF_PATH, "rb") as f:
        band = tomllib.load(f)["band"]
    with open(SOURCE_DIR / "dataset.json", "r") as f:
        data = json.load(f)
    fs = data["fs"]
    out_dirs = {name: d / CONFIGURATION for name, d in SPLIT_DIRS.items()}
    for d in out_dirs.values():
        if(d.exists()):
            raise FileExistsError(f"{d} already exists: remove it to build the datasets again")
    sos = signal.butter(band["filter_order"], [band["low_cutoff"], band["high_cutoff"]], btype="bandpass", fs=fs,
                        output="sos")
    split = split_positions(data["recordings"])
    header = {k: v for k, v in data.items() if k != "recordings"}
    header["source_dataset"] = str(SOURCE_DIR.relative_to(ROOT))
    header["hit_detection"] = {"band": band, "threshold": HIT_THRESHOLD, "min_gap_s": MIN_HIT_GAP_S}
    header["split"] = {"seed": SEED, "n_test": N_TEST, "n_val": N_VAL}
    out = {name: dict(header, recordings=[]) for name in out_dirs}
    n_hits = {name: 0 for name in out_dirs}
    for d in out_dirs.values():
        d.mkdir(parents=True)
    for rec in data["recordings"]:
        _, x = wavfile.read(SOURCE_DIR / rec["file"])
        arrivals = hit_arrivals(x.T.astype(np.float64), fs, sos)
        name = split[tuple(rec["source_pos"][:2])]
        shutil.copy2(SOURCE_DIR / rec["file"], out_dirs[name] / rec["file"])
        out[name]["recordings"].append(dict(rec, arrivals=arrivals.tolist()))
        n_hits[name] += len(arrivals)
        print(f"{rec['file']} {rec['source_pos'][:2]} -> {name}: {len(arrivals)} hits")
    for name, d in out_dirs.items():
        with open(d / "dataset.json", "w") as f:
            json.dump(out[name], f, indent=2)
        n_pos = len({tuple(r["source_pos"][:2]) for r in out[name]["recordings"]})
        print(f"{name}: {n_pos} positions, {len(out[name]['recordings'])} recordings, {n_hits[name]} hits -> {d}")


if(__name__ == "__main__"):
    main()
