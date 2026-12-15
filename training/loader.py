import numpy as np
import hashlib
import shutil
import torch
import tomllib
import json

from pathlib import Path
from scipy import signal as sps
from torch.utils.data import Dataset
from localization.cnn_attention import SELDNet, encode_pos, normalize_input, band_limits, create_filters, band_energies
from core.data import Sample

ROOT = Path(__file__).parent.parent
TRAIN_CONF_PATH = ROOT / "configs" / "train.toml"
DEFAULT_CONF_PATH = ROOT / "configs" / "default.toml"
CACHE_DIR = "cache"             # subfolder of the dataset with the filtered signals
CACHE_INFO = "cache.json"       # parameters the cache was computed with and length of every recording, written last
POOL_INFO = "pool.json"         # parameters of the walks of a signal pool (make_footstep.py), next to its WAVs
STEP_PEAK_S = 0.03              # [s] peak of a step after its onset_s in pool.json: the real steps are cut 30 ms
                                # before their peak (PRE_S of generate_wav.py, nrf5340-ble-time-sync/imu_dataset)
NOISE_MARGIN = 1000             # [samples] transient of the band-pass filter of the generated noise, discarded
SHIFT_MARGIN = 256              # [samples] read on each side of a window before shifting it and cut afterwards: largest
                                # physical shift ~27 samples (5.66 m at 1593 m/s, 7680 Hz)

class FootstepDataset(Dataset):
    """
    Dataset used to train the CnnAttention neural network for localization.
    data_dir is the folder of one dataset (with dataset.json), so of one sensor configuration: one network is trained
    for every configuration, since the network does not receive the sensor positions.
    Every recording is read with Sample, so it is filtered as in evaluate.py, block by block as in streaming.
    def_toml is the content of default.toml (band and stream hop).
    The filtered signal of every recording is computed once and saved in data_dir/cache/ (.npy);
    every window is then read from disk with a memory map, so the RAM does not grow with the size of the dataset.
    The cache is computed again if dataset.json or the parameters of def_toml that change the signal differ.
    Every element is a window of input_size samples of one recording and its target:
    x: (N, input_size) filtered signal of the sensors,
    y: (T, 3) for every frame (1, x / dist_scale, y / dist_scale), position from the array centre, if the frame is active,
    (0, 0, 0) otherwise.
    A frame is active if the arrival of at least one step of the recording falls inside it. The arrivals are read
    from the field "arrivals" of the recording in dataset.json when present (measured data: sample of the peak of
    every hit, written by the augmentation script); otherwise from the pool.json of the signal pool of the simulation
    (onset_s of every step + STEP_PEAK_S, again the peak), so the label does not depend on the band, on the
    duration of the filtered step or on its amplitude. The propagation delay (at most
    ~6 ms in a 4 x 4 m room at 1000 m/s, 2 % of a frame) is neglected.
    T is the number of frames of the output of the network for an input of input_size samples.
    The windows of a recording start every window_stride samples. With random_offset the first window of every
    recording starts at a random sample in [0, window_stride), drawn with a generator initialized with seed;
    make_windows() draws new offsets, so that calling it at every epoch the network sees all the starting points
    over the training with fewer windows per epoch. Without random_offset (validation) the windows are always the same.
    augmentation (training only, None = off): [augmentation] of train.toml, three independent parts applied in this
    order; the gain and the noise do not change the targets:
    - shift (shift_prob, shift_max_m, shift_speed, missing = off): with probability shift_prob the window, recorded
      with the source in p, is moved to a new position q, uniform in the rectangle of the sensors within shift_max_m
      from p. Sensor i is delayed by (|q - s_i| - |p - s_i|) / shift_speed (minus the mean over the sensors, only the
      differences matter), exact also for fractions of a sample, and the target becomes q. The waveform of every
      sensor stays the one of p, so only the delays agree with the target.
    - gain (gain_prob, gain_db_max, missing = off): with probability gain_prob every sensor of the window is
      multiplied by its own random gain, uniform in [-gain_db_max, gain_db_max] dB. The ratios of the amplitudes
      between the sensors become unreliable, while the delays do not change: the network has to use the delays.
    - noise (noise_prob, snr_db_min, snr_db_max): with probability noise_prob a window gets white Gaussian noise,
      independent per sensor, band-pass filtered in the band of def_toml (the cached signals are already filtered)
      and scaled by one factor for all the sensors so that power of the strongest sensor of the window / mean power
      of the noise = SNR, uniform in [snr_db_min, snr_db_max] dB.
    The draws of window k at epoch e come from generators seeded with (seed, e, k) for the noise, (seed, e, k, 1)
    for the gain and (seed, e, k, 2) for the shift: reproducible, different in every DataLoader worker, and every
    part draws the same values with and without the others.
    energy_branch (default False): for the energy branch of SELDNet every element becomes (x, e, y), with e (T, N * bands)
    = band_energies of the window after the augmentation and before normalize_input, in frames of frame_size samples,
    the same computation of CNNAttention. Not cached: computed from the window every time.
    """
    def __init__(self, data_dir: Path, input_size: int, window_stride: int,
            dist_scale: float, T: int, def_toml: dict, random_offset: bool = False, seed: int = 0,
            augmentation: dict | None = None, energy_branch: bool = False):
        super().__init__()
        self.energy_branch = energy_branch
        self.input_size = input_size
        self.dist_scale = dist_scale
        self.T = T
        self.frame_size = input_size // T
        self.def_toml = def_toml
        self.cache_dir = data_dir / CACHE_DIR
        self.rec_names = []     # stem of the WAV of every kept recording, name of its cache files
        self.lengths = []       # L of every kept recording
        self.source_pos = []
        self.arr_center = []
        self.arrivals = []      # sample index of the arrival of every step of every kept recording
        self.windows = []       # (recording index, first sample of the window)
        self.rng = np.random.default_rng(seed)
        self.random_offset = random_offset
        self.window_stride = window_stride
        self.seed = seed
        self.epoch = -1         # number of calls of make_windows() - 1, part of the seed of the augmentation
        aug = augmentation if augmentation is not None else {}
        self.noise = aug if aug.get("noise_prob", 0.0) > 0 else None
        self.gain = aug if aug.get("gain_prob", 0.0) > 0 and aug.get("gain_db_max", 0.0) > 0 else None
        self.shift = aug if aug.get("shift_prob", 0.0) > 0 and aug.get("shift_max_m", 0.0) > 0 else None
        if(self.noise is not None):
            band = def_toml["band"]
            with open(data_dir / "dataset.json", "r") as f:
                fs = json.load(f)["fs"]
            self.noise_sos = sps.butter(band["filter_order"], [band["low_cutoff"], band["high_cutoff"]],
                                        btype="bandpass", fs=fs, output="sos")

        if(not (data_dir / "dataset.json").is_file()):
            raise FileNotFoundError(f"{data_dir} is not a dataset: dataset.json not found")
        self.load_dataset(data_dir)
        if(self.energy_branch):             # after load_dataset: self.fs is read there
            self.energy_sos = create_filters(band_limits(def_toml), def_toml, self.fs)
        self.make_windows()

    def make_windows(self) -> None:
        """
        (recording index, first sample) of every window in self.windows. With random_offset the first window of every
        recording starts at a random sample in [0, window_stride), drawn again at every call (once per epoch in
        training), otherwise at 0.
        """
        self.windows = []
        self.epoch += 1
        for r, L in enumerate(self.lengths):
            offset = int(self.rng.integers(self.window_stride)) if self.random_offset else 0
            for start in range(offset, L - self.input_size + 1, self.window_stride):
                self.windows.append((r, start))

    def cache_params(self, dataset_dir: Path) -> dict:
        """
        Everything the cached signals depend on: content of dataset.json and parameters of def_toml.
        """
        with open(dataset_dir / "dataset.json", "rb") as f:
            json_hash = hashlib.sha256(f.read()).hexdigest()
        return {
            "dataset_json_sha256": json_hash,
            "band": self.def_toml["band"],
            "hop": self.def_toml["stream"]["hop"],
            "last_block": "partial",    # Sample.read returns the tail of the recording: caches built before are rebuilt
            "content": "signal",        # only the signal, no activity mask: caches built before (with mask) are rebuilt
        }

    def step_arrivals(self, rec: dict, fs: int, pools: dict) -> np.ndarray:
        """
        Sample index of the arrival of every step of a recording. If the recording has the field "arrivals" in
        dataset.json (measured data, sample indices of the peaks of the hits) they are used as they are.
        Otherwise (simulation): onset_s + STEP_PEAK_S of the steps of its source signal, read in the pool.json next
        to the signal (pools: folder -> signals of its pool.json, filled once per pool). Raises an error if the
        recording has neither arrivals nor a signal of a pool (e.g. a fixed signal without pool.json), since then
        the steps are not known.
        """
        if("arrivals" in rec):
            return np.array(rec["arrivals"], dtype=np.int64)                         # (n_steps,)
        if("signal" not in rec):
            raise ValueError(f"{rec['file']}: neither arrivals nor source signal in dataset.json, the step times "
                             f"are not known")
        signal = Path(rec["signal"])
        signal = signal if signal.is_absolute() else ROOT / signal
        pool_dir = signal.parent
        if(pool_dir not in pools):
            if(not (pool_dir / POOL_INFO).is_file()):
                raise FileNotFoundError(f"{rec['file']}: {pool_dir / POOL_INFO} not found, the step times of "
                                        f"{signal.name} are not known")
            with open(pool_dir / POOL_INFO, "r") as f:
                pool = json.load(f)
            if(pool["fs"] != fs):
                raise ValueError(f"{pool_dir / POOL_INFO} is at {pool['fs']} Hz, the dataset at {fs} Hz")
            pools[pool_dir] = {s["file"]: s for s in pool["signals"]}
        if(signal.name not in pools[pool_dir]):
            raise KeyError(f"{rec['file']}: {signal.name} not found in {pool_dir / POOL_INFO}")
        steps = pools[pool_dir][signal.name]["steps"]
        return np.array([round((s["onset_s"] + STEP_PEAK_S) * fs) for s in steps], dtype=np.int64)

    def load_dataset(self, dataset_dir: Path) -> None:
        """
        Read the list of the recordings in dataset.json and their length from the cache, building the cache first
        if it is missing, incomplete or computed with other parameters.
        """
        with open(dataset_dir / "dataset.json", "r") as f:
            data = json.load(f)
        self.fs = data["fs"]
        self.sensor_pos = np.array(data["sensor_pos"])[:, :2]                          # (N, 2)
        arr_center = self.sensor_pos.mean(axis=0)                                      # (2,)
        params = self.cache_params(dataset_dir)
        info_path = self.cache_dir / CACHE_INFO
        info = None
        if(info_path.is_file()):
            with open(info_path, "r") as f:
                info = json.load(f)
        if(info is None or info["params"] != params):
            info = self.build_cache(dataset_dir, data, params)
        else:
            print(f"Loading {dataset_dir.name}: cache in {self.cache_dir}")
        lengths = info["lengths"]       # file -> L, only the kept recordings
        pools = {}
        for rec in data["recordings"]:
            if(rec["file"] not in lengths):
                continue
            self.arrivals.append(self.step_arrivals(rec, data["fs"], pools))
            self.rec_names.append(Path(rec["file"]).stem)
            self.lengths.append(lengths[rec["file"]])
            self.source_pos.append(np.array(rec["source_pos"][:2]))                    # (2,)
            self.arr_center.append(arr_center)                                         # (2,)

    def build_cache(self, dataset_dir: Path, data: dict, params: dict) -> dict:
        """
        Filtered signal (N, L) float32 of every recording in the cache folder, then
        CACHE_INFO with the parameters and the lengths, written last so that an interrupted cache is built again.
        Returns the content of CACHE_INFO.
        """
        if(self.cache_dir.exists()):
            shutil.rmtree(self.cache_dir)
        self.cache_dir.mkdir()
        hop = params["hop"]
        band = params["band"]
        lengths = {}
        for i, rec in enumerate(data["recordings"]):
            print(f"Caching {dataset_dir.name}: recording {i + 1}/{len(data['recordings'])}", end="\r")
            sample = Sample(dataset_dir / "dataset.json", i, band["low_cutoff"], band["high_cutoff"], band["filter_order"],
                            data=data)
            signal = []
            block = sample.read(hop)
            while(block is not None):
                signal.append(block)
                block = sample.read(hop)
            if(len(signal) == 0):
                print(f"\nSkip {rec['file']}: shorter than one block of {hop} samples")
                continue
            name = Path(rec["file"]).stem
            signal = np.concatenate(signal, axis=1).astype(np.float32)                 # (N, L), whole recording
            np.save(self.cache_dir / f"{name}_signal.npy", signal)
            lengths[rec["file"]] = signal.shape[1]
        print()
        info = {"params": params, "lengths": lengths}
        with open(self.cache_dir / CACHE_INFO, "w") as f:
            json.dump(info, f, indent=4)
        return info

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, k: int) -> tuple[torch.Tensor, ...]:
        r, start = self.windows[k]
        # Memory maps: only the samples of the window are read from disk
        signal = np.load(self.cache_dir / f"{self.rec_names[r]}_signal.npy", mmap_mode="r")    # (N, L)
        x = signal[:, start:start + self.input_size]                            # (N, input_size)
        pos = self.source_pos[r]                                                # (2,)
        if(self.shift is not None):
            x, pos = self.shift_source(signal, start, pos, k)
        if(self.gain is not None):
            x = self.add_gain(x, k)
        if(self.noise is not None):
            x = self.add_noise(x, k)
        # Energies before normalize_input, which removes the amplitude ratios between the sensors
        e = band_energies(x, self.energy_sos, self.frame_size) if self.energy_branch else None    # (T, N * bands)
        x = normalize_input(x)                                                # (N, input_size) same normalization of CNNAttention
        # Frame t covers the samples [start + t * frame_size, start + (t + 1) * frame_size): active if a step arrives in it
        t_arr = (self.arrivals[r] - start) // self.frame_size                   # frame of every arrival (any integer)
        frame_active = np.zeros(self.T, dtype=bool)                            # (T,)
        frame_active[t_arr[(t_arr >= 0) & (t_arr < self.T)]] = True
        y = np.zeros((self.T, 3))
        for t in range(self.T):
            y[t, 1:] = encode_pos(pos, frame_active[t], self.arr_center[r], self.dist_scale)
            y[t, 0] = frame_active[t]
        if(e is not None):
            return torch.from_numpy(x), torch.from_numpy(e), torch.from_numpy(y).float()   # (N, input_size), (T, N * bands), (T, 3)
        return torch.from_numpy(x), torch.from_numpy(y).float()             # (N, input_size), (T, 3)

    def shift_source(self, signal: np.ndarray, start: int, p: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Window of signal (N, L) starting at start, moved from the source position p (2,) to a random position q with
        probability shift["shift_prob"] (see the class docstring). Returns the window (N, input_size) and its
        position (2,): q, or p if the window is unchanged.
        """
        stop = start + self.input_size
        rng = np.random.default_rng((self.seed, self.epoch, k, 2))
        if(rng.random() >= self.shift["shift_prob"]):
            return signal[:, start:stop], p
        r_max = self.shift["shift_max_m"]
        low = np.maximum(self.sensor_pos.min(axis=0), p - r_max)                # (2,)
        high = np.minimum(self.sensor_pos.max(axis=0), p + r_max)               # (2,)
        q = rng.uniform(low, high)
        while(np.linalg.norm(q - p) > r_max):
            q = rng.uniform(low, high)
        delay = (np.linalg.norm(self.sensor_pos - q, axis=1)
                 - np.linalg.norm(self.sensor_pos - p, axis=1)) / self.shift["shift_speed"]    # (N,) [s]
        delay = delay - delay.mean()
        # Window with a margin on both sides (zeros beyond the ends of the recording), so that the samples that wrap
        # around with the FFT fall in the margins
        left, right = max(start - SHIFT_MARGIN, 0), min(stop + SHIFT_MARGIN, signal.shape[1])
        x = np.pad(signal[:, left:right], ((0, 0), (SHIFT_MARGIN - (start - left), SHIFT_MARGIN - (right - stop))))
        f = np.fft.rfftfreq(x.shape[1], 1 / self.fs)                           # (F,)
        X = np.fft.rfft(x, axis=1) * np.exp(-2j * np.pi * f[None] * delay[:, None])            # (N, F)
        x = np.fft.irfft(X, x.shape[1], axis=1)[:, SHIFT_MARGIN:-SHIFT_MARGIN]  # (N, input_size)
        return x.astype(np.float32), q

    def add_gain(self, x: np.ndarray, k: int) -> np.ndarray:
        """
        Window x (N, input_size) with every sensor multiplied by its own random gain in [-gain_db_max, gain_db_max] dB,
        with probability gain["gain_prob"] (see the class docstring); x unchanged otherwise.
        """
        rng = np.random.default_rng((self.seed, self.epoch, k, 1))
        if(rng.random() >= self.gain["gain_prob"]):
            return x
        g_db = rng.uniform(-self.gain["gain_db_max"], self.gain["gain_db_max"], size=x.shape[0])   # (N,)
        return (x * 10 ** (g_db[:, None] / 20)).astype(np.float32)             # (N, input_size)

    def add_noise(self, x: np.ndarray, k: int) -> np.ndarray:
        """
        Window x (N, input_size) with band-pass Gaussian noise at a random SNR, with probability noise["noise_prob"]
        (see the class docstring); x unchanged otherwise.
        """
        rng = np.random.default_rng((self.seed, self.epoch, k))
        if(rng.random() >= self.noise["noise_prob"]):
            return x
        n = rng.standard_normal((x.shape[0], self.input_size + NOISE_MARGIN))  # (N, input_size + NOISE_MARGIN)
        n = sps.sosfilt(self.noise_sos, n, axis=1)[:, NOISE_MARGIN:]            # (N, input_size)
        snr_db = rng.uniform(self.noise["snr_db_min"], self.noise["snr_db_max"])
        p_signal = np.max(np.mean(np.square(x, dtype=np.float64), axis=1))      # strongest sensor
        p_noise = np.mean(np.square(n))
        scale = np.sqrt(p_signal / (p_noise * 10 ** (snr_db / 10)))
        return (x + scale * n).astype(np.float32)                              # (N, input_size)

def output_frames(N: int, input_size: int) -> int:
    """
    Number of frames T of the output of the network for an input of input_size samples.
    """
    with torch.no_grad():
        y = SELDNet(N).eval()(torch.zeros(1, N, input_size))                   # (1, T, 3)
    return y.shape[1]

def main() -> None:
    """
    Check of the first validation dataset: shapes of one element and fraction of active frames.
    """
    with open(TRAIN_CONF_PATH, "rb") as f:
        conf = tomllib.load(f)
    with open(DEFAULT_CONF_PATH, "rb") as f:
        def_toml = tomllib.load(f)
    win = conf["window"]
    val_dir = ROOT / conf["data"]["val_dir"]
    datasets = [d for d in sorted(val_dir.iterdir()) if (d / "dataset.json").is_file()]
    if(len(datasets) == 0):
        print(f"No datasets found in {val_dir}")
        return
    with open(datasets[0] / "dataset.json") as f:
        N = len(json.load(f)["sensor_pos"])
    T = output_frames(N, win["input_size"])
    dataset = FootstepDataset(datasets[0], win["input_size"], win["window_stride"],
                              win["dist_scale"], T, def_toml)
    print(f"Dataset {datasets[0].name}: T = {T}, windows: {len(dataset)}")
    x, y = dataset[0]
    print(f"x: {tuple(x.shape)} {x.dtype}, y: {tuple(y.shape)} {y.dtype}")
    print(y)

    n_active = 0
    for k in range(len(dataset)):
        y = dataset[k][1]
        n_active += int((y[:, 0] > 0.5).sum())
    print(f"Active frames: {100 * n_active / (len(dataset) * T):.1f} %")

if __name__ == "__main__":
    main()
