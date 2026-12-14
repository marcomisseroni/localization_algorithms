import json
import shutil
import numpy as np

from sim import simulate
from pathlib import Path
from scipy.io import wavfile

# Where the signals come from:
#   "simulation"  acoustic simulator with the signal pool, configurations of SENSOR_POS
#   "measured"    recorded hammer hits moved to new positions by changing the delays -> MEASURED_CONF
SOURCE = "simulation"
VAL_SPLIT = 0.0058466       # x30: 256 validation / 43530 training positions (0.15 = x1: 1451, 0.01734 = x10: 14508, 0.001761 = x100: 145116)
SIZE_TAG = "_x30"           # end of the name of the simulated configurations, to change with VAL_SPLIT ("" = the x10 datasets)

# SOURCE = "measured": every random position takes a hit of a random recorded position
MEASURED_SOURCE = "hammer"  # datasets of executables/augmented_dataset.py in data/{training,validation,test}/
MEASURED_CONF = "hammer_x100_cdist"
MEASURED_C = 1593.0         # [m/s] real speed of the floor, fitted on the delays of the training hits (results/floor_tests/README.md)
MEASURED_C_RANGE = (1400.0, 1800.0)     # [m/s] speed of the delays of the new position, uniform, drawn per recording
                                        # (MEASURED_C, MEASURED_C) = constant speed, as in hammer_x100
INPUT_SIZE = 12000          # [samples] input_size and window_stride of configs/train.toml
WINDOW_STRIDE = 4800
SEGMENT = INPUT_SIZE + WINDOW_STRIDE    # [samples] length of every new recording: one window for every random offset
SHIFT_MARGIN = 1024         # [samples] read around a segment before the shift and cut afterwards (largest shift: ~31)
FADE = 128                  # [samples] fade in and out of every segment

# First test with the floor parameters (11/30): 4 x 4 m square of sensors (similar to the demo), sources only inside
ROOM_DIM = [4, 4, 3]        # [m] the room is the square of the sensors: sources and localizer estimates inside it
MARGIN = 0.02               # [m] minimum distance of the sources from the walls (= from the sides of the square); it was 0.2, but
                            # the measured hits are also on the sides. Not 0: a source must be >= 1 cm from every sensor
C = 1593.0                 # [m/s] fixed speed, fitted on the hammer onsets in 850-2400 Hz (results/floor_tests/README.md); before it was
                            # 1000, and 906 in the sq4x4_10db run (300-400 Hz, calc_vel_onset.py)
DECAY_EXPONENT = 0.5        # amplitude ~ d^-0.5: wave spreading in the plane of the floor
ATTENUATION = 0.45          # [1/m] absorption alpha, provisional (Z, 280-600 Hz, source assumed 2 m from S1)
Z = 1.0                     # [m] height of sensors and sources, the same for both (the localization is 2D)
VAL_GRID_SIDE = 16         # validation grid of VAL_GRID_SIDE x VAL_GRID_SIDE positions
TEST_GRID_SIDE = 16         # test grid of TEST_GRID_SIDE x TEST_GRID_SIDE positions, even: with an odd side
                            # a node is in the centre of the room, on the central sensor of the Y
FS = 7680                   # [Hz] nominal ODR of the IMU (LSM6DSV16BX) of the floor sensors, the same of the demo
SEED = 0

ROOT = Path(__file__).parent.parent
VALIDATION_DIR = ROOT / "data" / "validation"
TRAINING_DIR = ROOT / "data" / "training"
TEST_DIR = ROOT / "data" / "test"
SIGNAL_POOL = ROOT / "sim" / "test_signals" / "pool"

# Propagation speed (speed_mode of sim.simulate):
#   "fixed"         C at every frequency                                                    -> sq4x4c1200_10db
#                   (sq4x4_10db = old run at 906 m/s, 300-400 Hz)
#   "profile"       v_med of SPEED_FILE at the centre of every band, the same for all the recordings -> sq4x4prof_10db
#   "distribution"  v_p25 + u * (v_p75 - v_p25), u ~ U(0, 1) drawn per recording            -> sq4x4dist_10db
#   "fixed_distribution"  constant c (no dispersion) drawn per recording, c ~ U(C_RANGE)   -> sq4x4cdist<min>-<max>_..
# The bands cover only the reliable scales of the file (contiguous valid scales 841.7-2427.3 Hz), the same band of the
# band-pass filter of configs/default.toml; 8 log-spaced bands, speeds ~860-1375 m/s (v_med)
SPEED_MODE = "fixed"
C_RANGE = (1400.0, 1800.0) # [m/s] range of the uniform distribution of "fixed_distribution", around the speed of the floor
                            # measured with the hammer in 850-2400 Hz (1593 m/s); it was 850-1200
DELAY_ERROR_STD = 0.22e-3   # [s] random error of the arrival time of every sensor: the delays between two sensors measured on
                            # the floor differ from one constant speed by ~0.31 ms RMS = 0.22 * sqrt(2); 0 = ideal delays
SENSOR_SNR_DB = (5.0, 35.0)    # [dB] SNR of every sensor, uniform and independent of the distance: with the same noise on every sensor
                            # the network reads the position from the SNR and ignores the delays. This range gives in 850-2400 Hz hits
                            # 20-50 dB above the noise (5-95 %), the hammer recordings 23-57 dB. None = same noise on every sensor (20 dB)
SPEED_TAG = {"fixed": f"c{C:.0f}", "profile": "prof", "distribution": "dist",
             "fixed_distribution": f"cdist{C_RANGE[0]:.0f}-{C_RANGE[1]:.0f}"}
DELAY_TAG = f"err{1e6 * DELAY_ERROR_STD:.0f}us" if DELAY_ERROR_STD > 0 else ""
SNR_TAG = "20db" if SENSOR_SNR_DB is None else f"snr{SENSOR_SNR_DB[0]:.0f}-{SENSOR_SNR_DB[1]:.0f}"
SPEED_FILE = ROOT / "sim" / "speed" / "2026-11-30_12-47-03_802005769_vel_z.yaml"
BAND_EDGES = np.geomspace(850.0, 2400.0, 9).tolist()

# Same formations of the old campaign, with the centre of the array in the centre of the room (35, 35).
# The aperture is the maximum distance between two sensors, both formations are rotated by 10 deg:
# Y: one sensor in the centre and three at 120 deg (100, 220, 340 deg) at distance aperture / sqrt(3)
# square: vertices at 235, 325, 55, 145 deg at distance aperture / 2 (half diagonal)
# Name: <layout>_<aperture>m_<SNR>db, with p instead of the decimal point (3p5m = 3.5 m)
#SENSOR_POS = {
#    "y_3p5m_10db": np.array([[35.000, 35.000, Z], [34.649, 36.990, Z], [33.452, 33.701, Z], [36.899, 34.309, Z]]),
#    "y_7m_10db": np.array([[35.000, 35.000, Z], [34.298, 38.980, Z], [31.904, 32.402, Z], [38.798, 33.618, Z]]),
#    "y_10m_10db": np.array([[35.000, 35.000, Z], [33.997, 40.686, Z], [30.577, 31.289, Z], [40.425, 33.025, Z]]),
#    "sq_3p5m_10db": np.array([[33.996, 33.566, Z], [36.434, 33.996, Z], [36.004, 36.434, Z], [33.566, 36.004, Z]]),
#    "sq_7m_10db": np.array([[32.992, 32.133, Z], [37.867, 32.992, Z], [37.008, 37.867, Z], [32.133, 37.008, Z]]),
#    "sq_10m_10db": np.array([[32.132, 30.904, Z], [39.096, 32.132, Z], [37.868, 39.096, Z], [30.904, 37.868, Z]]),
#}

#SENSOR_POS = {
#    "y_7m_10db": np.array([[35.000, 35.000, Z], [34.298, 38.980, Z], [31.904, 32.402, Z], [38.798, 33.618, Z]]),
#}

# 4 x 4 m square, one sensor in every corner of the room (ROOM_DIM): side 4 m, aperture (diagonal) 5.66 m
# Name: sq4x4<SPEED_TAG>_10db, the tag of SPEED_MODE tells apart the datasets of the same array
SENSOR_POS = {
    f"sq4x4{SPEED_TAG[SPEED_MODE]}{DELAY_TAG}_{SNR_TAG}{SIZE_TAG}": np.array([[0.0, 0.0, Z], [4.0, 0.0, Z], [4.0, 4.0, Z], [0.0, 4.0, Z]]),
}

def grid(n_side: int, centered: bool, seed: int) -> np.ndarray:
    """
    Grid of n_side x n_side source positions (n_side**2, 3) inside the room, at least MARGIN from the walls.
    centered = False: the nodes include the borders of the area, centered = True: the nodes are the centres of
    n_side x n_side cells.
    Every node is then moved by a random offset, uniform in +-step/2 on x and y (step = side of the area / n_side),
    drawn with a generator initialized with seed, so that it stays close to its node and the room is still covered
    uniformly; the positions are clipped to the area at least MARGIN from the walls (the nodes on the borders of
    the not centered grid can only move inwards).
    """
    step = (ROOM_DIM[0] - 2 * MARGIN) / n_side
    if(centered):
        coords = MARGIN + step * (np.arange(n_side) + 0.5)
    else:
        coords = np.linspace(MARGIN, ROOM_DIM[0] - MARGIN, n_side)
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    pos = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, Z)))
    rng = np.random.default_rng(seed)
    pos[:, :2] += rng.uniform(-step / 2, step / 2, size=(pos.shape[0], 2))
    pos[:, :2] = np.clip(pos[:, :2], MARGIN, ROOM_DIM[0] - MARGIN)
    return pos

def conf_snr(conf: str) -> int | None:
    """
    SNR [dB] at the end of the name of the configuration (e.g. sq4x4c1593_20db), None with SENSOR_SNR_DB.
    """
    return None if SENSOR_SNR_DB is not None else int(conf.removesuffix(SIZE_TAG).rsplit("_", 1)[-1].split("db")[0])

def make_dataset(out_dir: Path, sensor_pos: np.ndarray, source_pos: np.ndarray, snr_db: float | None, seed: int) -> None:
    """
    Simulate one dataset, skipped if it already exists (dataset.json is written only at the end of a simulation).
    """
    if((out_dir / "dataset.json").is_file()):
        print(f"Skip {out_dir.relative_to(ROOT)}: already present")
        return
    print(f"Generating {out_dir.relative_to(ROOT)}")
    # overwrite=True only replaces an interrupted simulation, a complete one is skipped above
    simulate(out_dir, sensor_pos, source_pos, FS, snr_db, room=tuple(ROOM_DIM), seed=seed,
             overwrite=True, signal_pool=SIGNAL_POOL, c=C, speed_mode=SPEED_MODE, speed_file=SPEED_FILE,
             band_edges=BAND_EDGES, decay_exponent=DECAY_EXPONENT, attenuation=ATTENUATION, c_range=C_RANGE,
             delay_error_std=DELAY_ERROR_STD, sensor_snr_db=SENSOR_SNR_DB)

def generate_val_datasets() -> None:
    """
    Fill up the validation dataset folder, using a fixed number of simulations.
    """
    source_pos = grid(VAL_GRID_SIDE, centered=True, seed=SEED + 1)
    for conf, sensor_pos in SENSOR_POS.items():
        snr_db = conf_snr(conf)
        make_dataset(VALIDATION_DIR / conf, sensor_pos, source_pos, snr_db, SEED + 1)

def generate_train_datasets() -> None:
    """
    Generate train dataset using the existing configurations and generating random points
    for the source position, iterating to have the pre-set validation-training split.
    """
    training_dim = training_size()
    rng = np.random.default_rng(SEED)
    source_pos = np.full((training_dim, 3), Z)
    source_pos[:, 0] = rng.uniform(MARGIN, ROOM_DIM[0] - MARGIN, training_dim)
    source_pos[:, 1] = rng.uniform(MARGIN, ROOM_DIM[1] - MARGIN, training_dim)
    for conf, sensor_pos in SENSOR_POS.items():
        snr_db = conf_snr(conf)
        make_dataset(TRAINING_DIR / conf, sensor_pos, source_pos, snr_db, SEED + 2)

def generate_test_datasets() -> None:
    """
    Same but for test data
    """
    source_pos = grid(TEST_GRID_SIDE, centered=False, seed=SEED + 3)
    for conf, sensor_pos in SENSOR_POS.items():
        snr_db = conf_snr(conf)
        make_dataset(TEST_DIR / conf, sensor_pos, source_pos, snr_db, SEED + 3)

def training_size() -> int:
    """
    Number of training positions that gives VAL_SPLIT with a validation grid of VAL_GRID_SIDE x VAL_GRID_SIDE.
    """
    return round((1 - VAL_SPLIT) * VAL_GRID_SIDE**2 / VAL_SPLIT)

def shift_channels(x: np.ndarray, delay: np.ndarray) -> np.ndarray:
    """
    x (N, L) with channel i delayed by delay[i] samples (N,), exact also for fractions of a sample: the phase of every
    frequency is changed, the amplitude is not. The samples wrap around at the ends, so they have to be cut.
    """
    f = np.fft.rfftfreq(x.shape[1])                                            # (F,) [cycles / sample]
    X = np.fft.rfft(x, axis=1) * np.exp(-2j * np.pi * f[None] * delay[:, None])  # (N, F)
    return np.fft.irfft(X, x.shape[1], axis=1)                                 # (N, L)

def generate_measured_train_dataset(out_dir: Path) -> None:
    """
    Training dataset from the recorded hammer hits (data/training/<MEASURED_SOURCE>, only the training positions).
    For each of training_size() random positions q in the square of the sensors: a recorded position p is
    drawn at random, one of its hits is drawn at random and SEGMENT samples of the recording around it are cut; sensor i is
    delayed by |q - s_i| / c - |p - s_i| / MEASURED_C (minus the mean over the sensors, only the differences matter) and
    the source position of the new recording is q. The recorded delays of p were produced by the floor, so they are
    removed with MEASURED_C; those of q are added with the speed c of the recording, uniform in MEASURED_C_RANGE. Waveforms and amplitudes stay the recorded ones.
    The hit falls at a random sample of the part of the segment that is inside the window of the loader for every
    random offset. A segment can contain other hits of the same recording: same position, so same delays and label.
    """
    source_dir = TRAINING_DIR / MEASURED_SOURCE
    with open(source_dir / "dataset.json", "r") as f:
        data = json.load(f)
    fs = data["fs"]
    sensors = np.array(data["sensor_pos"])[:, :2]                              # (N, 2)
    signals, hits = [], {}      # hits: recorded position -> list of (index of the recording, sample of the hit)
    for r, rec in enumerate(data["recordings"]):
        _, x = wavfile.read(source_dir / rec["file"])
        signals.append(x.T.astype(np.float64))                                 # (N, L)
        last = signals[r].shape[1] - SHIFT_MARGIN
        # Only the hits that fit in a segment with its margins
        hits.setdefault(tuple(rec["source_pos"][:2]), []).extend(
            (r, a) for a in rec["arrivals"] if SHIFT_MARGIN <= a < last and last - SHIFT_MARGIN >= SEGMENT)
    hits = {p: h for p, h in hits.items() if len(h) > 0}
    recorded = np.array(list(hits))                                            # (P, 2)
    n = training_size()
    rng = np.random.default_rng(SEED)
    low, high = sensors.min(axis=0), sensors.max(axis=0)
    fade = np.ones(SEGMENT)     # short fade at the ends: no step that would ring in the band-pass filter
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(FADE) + 0.5) / FADE)
    fade[:FADE], fade[-FADE:] = ramp, ramp[::-1]
    recordings = []
    for k in range(n):
        q = rng.uniform(low, high)                                             # (2,)
        # Not the closest position: with p near q the network can recognize the hit and ignore the delays
        p = recorded[rng.integers(len(recorded))]                              # (2,)
        choices = hits[tuple(p)]
        r, hit = choices[rng.integers(len(choices))]
        x = signals[r]
        start = int(np.clip(hit - rng.integers(WINDOW_STRIDE, INPUT_SIZE), SHIFT_MARGIN,
                            x.shape[1] - SHIFT_MARGIN - SEGMENT))
        c = rng.uniform(*MEASURED_C_RANGE)                                     # [m/s] speed of this recording
        delay = (np.linalg.norm(sensors - q, axis=1) / c
                 - np.linalg.norm(sensors - p, axis=1) / MEASURED_C) * fs      # (N,) [samples]
        delay = delay - delay.mean()
        y = x[:, start - SHIFT_MARGIN:start + SEGMENT + SHIFT_MARGIN]
        y = shift_channels(y - y.mean(axis=1, keepdims=True), delay)[:, SHIFT_MARGIN:-SHIFT_MARGIN] * fade    # (N, SEGMENT)
        arrivals = np.array(data["recordings"][r]["arrivals"]) - start
        arrivals = arrivals[(arrivals >= 0) & (arrivals < SEGMENT)]
        name = f"rec{k:05d}.wav"
        wavfile.write(out_dir / name, fs, y.T.astype(np.float32))
        recordings.append({"file": name, "source_pos": [float(q[0]), float(q[1]), data["recordings"][r]["source_pos"][2]],
                           "n_samples": SEGMENT, "arrivals": arrivals.tolist(),
                           "recorded_file": data["recordings"][r]["file"], "recorded_pos": p.tolist(),
                           "speed": float(c)})
        if((k + 1) % 500 == 0 or k + 1 == n):
            print(f"Generating {out_dir.relative_to(ROOT)}: {k + 1}/{n}", end="\r")
    print()
    header = {k: v for k, v in data.items() if k != "recordings"}
    header["shifted_hits"] = {"source": str(source_dir.relative_to(ROOT)), "speed": MEASURED_C,
                              "speed_range": list(MEASURED_C_RANGE), "seed": SEED,
                              "segment": SEGMENT}
    # Written last: without dataset.json the dataset is incomplete and is generated again
    with open(out_dir / "dataset.json", "w") as f:
        json.dump(dict(header, recordings=recordings), f)

def generate_measured_datasets() -> None:
    """
    data/{training,validation,test}/<MEASURED_CONF>: training with the moved hits, validation and test copied from
    MEASURED_SOURCE, so only real hits in positions that are never used to generate the training.
    """
    for split_dir in (VALIDATION_DIR, TEST_DIR, TRAINING_DIR):
        out_dir = split_dir / MEASURED_CONF
        if((out_dir / "dataset.json").is_file()):
            print(f"Skip {out_dir.relative_to(ROOT)}: already present")
            continue
        if(out_dir.exists()):
            shutil.rmtree(out_dir)      # interrupted generation
        if(split_dir == TRAINING_DIR):
            out_dir.mkdir(parents=True)
            generate_measured_train_dataset(out_dir)
        else:
            shutil.copytree(split_dir / MEASURED_SOURCE, out_dir, ignore=shutil.ignore_patterns("cache"))
            print(f"Copied {split_dir.relative_to(ROOT) / MEASURED_SOURCE} to {out_dir.relative_to(ROOT)}")

def main() -> None:
    if(SOURCE == "measured"):
        generate_measured_datasets()
        return
    if(SOURCE != "simulation"):
        raise ValueError(f"Unknown SOURCE {SOURCE}: simulation or measured")
    generate_val_datasets()
    generate_train_datasets()
    generate_test_datasets()

if __name__ == "__main__":
    main()
