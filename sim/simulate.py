import numpy as np
import shutil
import json
import yaml

from dataclasses import replace
from pathlib import Path
from scipy.io import wavfile
from sim.engine import SimulationConfig, load_mono_wav
from sim.engine import simulate as simulate_recording

ROOT = Path(__file__).parent.parent
DEFAULT_SIGNAL = ROOT / "sim" / "test_signals" / "footstep_walk.wav"
FORMAT_VERSION = 3
SIGNAL_RNG_KEY = 1      # second word of the seed of the generator of the signal choice, separate from the noise one
SPEED_RNG_KEY = 2       # second word of the seed of the generator of the speed curves ("distribution")
DELAY_RNG_KEY = 3       # second word of the seed of the generator of the delay errors (delay_error_std)
SNR_RNG_KEY = 4         # second word of the seed of the generator of the SNR of every sensor (sensor_snr_db)
SPEED_MODES = ("fixed", "profile", "distribution", "fixed_distribution")

def simulate(out_dir: str | Path, sensor_pos: np.ndarray, source_pos: np.ndarray, fs: int, snr_db: float | np.ndarray | None,
             signal: str | Path = DEFAULT_SIGNAL, signal_pool: str | Path | None = None, c: float = 343.42,
             model: str = "free_field", room: tuple[float, float, float] = (50.0, 50.0, 3.0),
             wall_absorption: float = 0.35, reflection_order: int = 2, seed: int = 0, overwrite: bool = False,
             speed_mode: str = "fixed", speed_file: str | Path | None = None, band_edges: list[float] | None = None,
             decay_exponent: float = 1.0, attenuation: float | list[float] = 0.0,
             c_range: tuple[float, float] | None = None, delay_error_std: float = 0.0,
             sensor_snr_db: tuple[float, float] | None = None) -> Path:
    """
    Simulate one recording for every source position and write the dataset in out_dir:
        dataset.json    common information (fs, sensor positions, simulation parameters) and the list of the recordings,
                        each with the source signal it was simulated with
        recXXXX.wav     one float32 WAV per recording, channel i = sensor i of sensor_pos, physical amplitudes
    sensor_pos: (N, 3) [m]
    source_pos: (R, 3) [m], one recording for every row ((3,) for a single recording)
    snr_db: SNR of every recording, a number for all of them, (R,) for one value per recording, None for no noise.
    The white noise is independent on every sensor, the SNR is referred to the power of the strongest sensor
    during the event. seed sets the noise.
    signal: source WAV of every recording, used if signal_pool is None.
    signal_pool: folder of source WAVs; if given, every recording uses one of them chosen at random (uniform, with
    repetition). The choice depends only on seed and on the sorted file names, and uses a generator separate from the
    noise, so without signal_pool the datasets are the same as before its introduction.
    model: "free_field" or "shoebox" (room, wall_absorption and reflection_order are used only by "shoebox",
    except room that is saved in any case).
    Propagation speed (speed_mode):
        "fixed"         c for every frequency (with band_edges: c in every band, only the absorption changes per band)
        "profile"       one speed per band, v_med of speed_file at the centre of the band, the same for all the recordings
        "distribution"  one speed curve per recording: u ~ U(0, 1) drawn per recording (seeded, generator separate
                        from noise and signal), speed of band k = v_p25 + u * (v_p75 - v_p25) of speed_file; the same u
                        for all the bands, so the whole curve moves keeping its shape
        "fixed_distribution"  one constant speed per recording, c ~ U(c_range[0], c_range[1]) drawn per recording
                        (same generator of "distribution"), the same in every band (no dispersion); needs band_edges
                        and c_range, c is ignored
    c_range: (c_min, c_max) [m/s] of "fixed_distribution".
    speed_file: YAML written by calc_vel_onset.py (nrf5340-ble-time-sync/imu_dataset): lists freq_hz, v_med, v_p25,
    v_p75, valid. Only the valid scales are used, interpolated on log(f); a band centre outside the valid range is an
    error (no extrapolation). Required by "profile" and "distribution".
    band_edges: K + 1 increasing frequencies [Hz] of the K bands, required by "profile" and "distribution". The content
    below the first edge goes with the first band, the content above the last edge with the last band.
    decay_exponent: amplitude ~ d^(-decay_exponent), 1 = sphere (air, default, as before), 0.5 = plane (floor).
    attenuation: absorption alpha [1/m], amplitude ~ exp(-alpha * d): one value, or K values (one per band, with
    band_edges).
    delay_error_std: standard deviation [s] of a random error of the arrival time, Gaussian, drawn for every sensor and every
    recording (generator separate from the others): the difference between the real floor and one constant speed. The
    error of the delay between two sensors is sqrt(2) times larger. 0 = no error, same datasets as before.
    sensor_snr_db: (min, max) [dB]. If given, snr_db is not used: every sensor of every recording has its own SNR, uniform in this
    range, referred to the power of that sensor during the event. With snr_db the noise is the same on every sensor, so the SNR of
    a sensor depends on its distance and a network can read the position from it, also when the amplitudes are normalized;
    here the SNR says nothing about the position, only the delays do.
    With the defaults (fixed, no bands, decay_exponent 1, attenuation 0) the result is the same as before.
    Returns out_dir.
    """
    out_dir = Path(out_dir)
    sensor_pos = np.asarray(sensor_pos, dtype=float)
    source_pos = np.atleast_2d(np.asarray(source_pos, dtype=float))
    R = source_pos.shape[0]
    if(sensor_pos.ndim != 2 or sensor_pos.shape[1] != 3):
        raise ValueError(f"sensor_pos must be (N, 3), got {sensor_pos.shape}")
    if(source_pos.shape[1] != 3):
        raise ValueError(f"source_pos must be (R, 3), got {source_pos.shape}")
    if(snr_db is None or sensor_snr_db is not None):
        snr = [None] * R
    else:
        snr = np.broadcast_to(np.asarray(snr_db, dtype=float), (R,))
    if(out_dir.exists() and any(out_dir.iterdir())):
        if(not overwrite):
            raise FileExistsError(f"{out_dir} is not empty, use overwrite=True to replace it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    edges = None if band_edges is None else tuple(float(e) for e in band_edges)
    speeds, c_ref = band_speeds(speed_mode, speed_file, edges, c, R, seed, c_range)  # (R, K) or None, reference c
    if(np.ndim(attenuation) == 0):
        band_att = None
        att = float(attenuation)
    else:
        if(edges is None or len(attenuation) != len(edges) - 1):
            raise ValueError("attenuation per band needs band_edges with one band per value")
        band_att = tuple(float(a) for a in attenuation)
        att = 0.0
    config = SimulationConfig(sample_rate=fs, speed_of_sound=c_ref, model=model, room_dimensions=tuple(room),
                              wall_absorption=wall_absorption, reflection_order=reflection_order,
                              decay_exponent=decay_exponent, attenuation=att, band_edges=edges,
                              band_attenuations=band_att)
    if(delay_error_std < 0):
        raise ValueError(f"delay_error_std must not be negative, got {delay_error_std}")
    delay_errors = np.random.default_rng([seed, DELAY_RNG_KEY]).normal(0.0, delay_error_std, (R, sensor_pos.shape[0]))  # (R, N) [s]
    sensor_snr = None
    if(sensor_snr_db is not None):
        sensor_snr = np.random.default_rng([seed, SNR_RNG_KEY]).uniform(*sensor_snr_db, (R, sensor_pos.shape[0]))      # (R, N) [dB]
    rec_signals = choose_signals(signal, signal_pool, R, seed)
    audio_cache = {}        # path -> audio, every signal of the pool is read once
    rng = np.random.default_rng(seed)

    recordings = []
    for r in range(R):
        print(f"Recording {r + 1}/{R}")
        if(rec_signals[r] not in audio_cache):
            audio_cache[rec_signals[r]] = load_mono_wav(rec_signals[r], fs)
        audio = audio_cache[rec_signals[r]]
        rec_config = config if speeds is None else replace(config, band_speeds=tuple(speeds[r]))
        if(delay_error_std > 0):
            rec_config = replace(rec_config, sensor_delays=tuple(delay_errors[r]))
        x = simulate_recording(audio, sensor_pos, source_pos[r], rec_config).signals   # (L, N)
        if(snr[r] is not None):
            x = add_noise(x, snr[r], rng)
        if(sensor_snr is not None):
            x = add_sensor_noise(x, sensor_snr[r], rng)
        file_name = f"rec{r:04d}.wav"
        wavfile.write(out_dir / file_name, fs, x.astype(np.float32))
        recordings.append({
            "file": file_name,
            "source_pos": source_pos[r].tolist(),
            "snr_db": None if snr[r] is None else float(snr[r]),
            "sensor_snr_db": None if sensor_snr is None else [round(float(v), 2) for v in sensor_snr[r]],
            "n_samples": x.shape[0],
            "signal": signal_name(rec_signals[r]),
            "band_speeds": None if speeds is None else [round(float(v), 2) for v in speeds[r]],
            "delay_errors": delay_errors[r].tolist() if delay_error_std > 0 else None,
        })

    # Written at the end, so that a folder without dataset.json is an interrupted simulation
    dataset = {
        "format_version": FORMAT_VERSION,
        "origin": "simulated",
        "fs": fs,
        "sensor_pos": sensor_pos.tolist(),
        "simulation": {
            "c": c_ref,
            "speed_mode": speed_mode,
            "speed_file": None if speed_file is None else signal_name(speed_file),
            "c_range": None if c_range is None else [float(v) for v in c_range],
            "band_edges": None if edges is None else list(edges),
            "decay_exponent": decay_exponent,
            "delay_error_std": delay_error_std,
            "sensor_snr_db": None if sensor_snr_db is None else [float(v) for v in sensor_snr_db],
            "attenuation": att if band_att is None else list(band_att),
            "model": model,
            "room": list(room),
            "wall_absorption": wall_absorption,
            "reflection_order": reflection_order,
            "signal_pool": None if signal_pool is None else signal_name(signal_pool),
            "seed": seed,
        },
        "recordings": recordings,
    }
    with open(out_dir / "dataset.json", "w") as f:
        json.dump(dataset, f, indent=4)
    return out_dir

def band_speeds(speed_mode: str, speed_file: str | Path | None, edges: tuple[float, ...] | None, c: float, R: int,
                seed: int, c_range: tuple[float, float] | None = None) -> tuple[np.ndarray | None, float]:
    """
    Speed of every band for every recording, (R, K), and the reference speed saved as simulation.c (the speed
    used by the localizers that need one):
        "fixed"         (R, K) all c if edges is given, None (no bands) otherwise; reference c
        "profile"       v_med at the band centres, the same for every recording; reference median of v_med
        "distribution"  v_p25 + u * (v_p75 - v_p25), one u per recording; reference median of v_med
        "fixed_distribution"  c ~ U(c_range) per recording, the same in every band; reference centre of c_range
    The centre of a band is the geometric mean of its edges (the scales of calc_vel_onset.py are log-spaced).
    """
    if(speed_mode not in SPEED_MODES):
        raise ValueError(f"speed_mode must be one of {SPEED_MODES}, got {speed_mode!r}")
    if(speed_mode == "fixed"):
        if(edges is None):
            return None, float(c)
        return np.full((R, len(edges) - 1), float(c)), float(c)
    if(speed_mode == "fixed_distribution"):
        if(edges is None or c_range is None):
            raise ValueError("speed_mode 'fixed_distribution' needs band_edges and c_range")
        c_min, c_max = float(c_range[0]), float(c_range[1])
        if(not 0 < c_min <= c_max):
            raise ValueError(f"c_range must be 0 < c_min <= c_max, got {c_range}")
        rng = np.random.default_rng([seed, SPEED_RNG_KEY])
        c_rec = rng.uniform(c_min, c_max, size=(R, 1))                      # (R, 1) one draw per recording
        return np.tile(c_rec, (1, len(edges) - 1)), (c_min + c_max) / 2    # (R, K)

    if(speed_file is None or edges is None):
        raise ValueError(f"speed_mode {speed_mode!r} needs speed_file and band_edges")
    edges_arr = np.asarray(edges, dtype=float)
    centres = np.sqrt(edges_arr[:-1] * edges_arr[1:])                       # (K,)
    v_med, v_p25, v_p75 = read_speed_file(speed_file, centres)              # (K,) each
    c_ref = float(np.median(v_med))
    if(speed_mode == "profile"):
        return np.tile(v_med, (R, 1)), c_ref
    rng = np.random.default_rng([seed, SPEED_RNG_KEY])
    u = rng.uniform(size=(R, 1))                                            # (R, 1) one draw per recording
    return v_p25 + u * (v_p75 - v_p25), c_ref                               # (R, K)

def read_speed_file(speed_file: str | Path, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    v_med, v_p25, v_p75 of the YAML of calc_vel_onset.py at the frequencies centres (K,), interpolated on log(f)
    between the valid scales only. Raises ValueError if a centre is outside the frequency range of the valid scales.
    """
    with open(speed_file, "r") as f:
        data = yaml.safe_load(f)
    freq = np.asarray(data["freq_hz"], dtype=float)
    valid = np.asarray(data["valid"], dtype=bool)
    if(not np.any(valid)):
        raise ValueError(f"{speed_file} has no valid scale")
    f_ok = freq[valid]
    out_of_range = (centres < f_ok.min()) | (centres > f_ok.max())
    if(np.any(out_of_range)):
        raise ValueError(f"band centres {np.round(centres[out_of_range], 1).tolist()} Hz are outside the valid scales "
                         f"of {speed_file} ({f_ok.min():.1f}-{f_ok.max():.1f} Hz, {int(valid.sum())} valid scales)")
    out = []
    for key in ("v_med", "v_p25", "v_p75"):
        v = np.asarray(data[key], dtype=float)[valid]
        out.append(np.interp(np.log(centres), np.log(f_ok), v))
    return out[0], out[1], out[2]

def choose_signals(signal: str | Path, signal_pool: str | Path | None, R: int, seed: int) -> list[Path]:
    """
    Source signal of every recording: signal for all of them if signal_pool is None, otherwise one WAV of the folder
    signal_pool per recording, chosen uniformly with repetition. The files are sorted by name, so that the choice
    with the same seed does not depend on the order of the filesystem.
    """
    if(signal_pool is None):
        return [Path(signal)] * R
    pool = sorted(Path(signal_pool).glob("*.wav"))
    if(len(pool) == 0):
        raise FileNotFoundError(f"no WAV file in the signal pool {signal_pool}")
    rng = np.random.default_rng([seed, SIGNAL_RNG_KEY])
    idx = rng.integers(len(pool), size=R)       # (R,)
    return [pool[i] for i in idx]

def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """
    Add white Gaussian noise, independent on every sensor.
    The SNR is referred to the mean power of the strongest sensor over its active samples
    (|x| above 1% of its peak), so that the silence around the event does not lower it.
    """
    # x: (L, N)
    noise_std = np.sqrt(max(event_powers(x)) / 10**(snr_db / 10))
    return x + noise_std * rng.standard_normal(x.shape)

def add_sensor_noise(x: np.ndarray, snr_db: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Add white Gaussian noise with a different SNR on every sensor, snr_db (N,), each referred to the power of that sensor.
    """
    # x: (L, N)
    noise_std = np.sqrt(np.array(event_powers(x)) / 10**(snr_db / 10))      # (N,)
    return x + noise_std * rng.standard_normal(x.shape)

def event_powers(x: np.ndarray) -> list[float]:
    """
    Mean power of every sensor over its active samples (|x| above 1% of its peak).
    """
    # x: (L, N)
    powers = []
    for ch in range(x.shape[1]):
        active = np.abs(x[:, ch]) > 0.01 * np.max(np.abs(x[:, ch]))
        powers.append(np.mean(x[active, ch]**2))
    return powers

def signal_name(signal: str | Path) -> str:
    """
    Path of the source signal relative to the project root if it is inside it, absolute otherwise.
    """
    path = Path(signal).resolve()
    if(path.is_relative_to(ROOT)):
        return str(path.relative_to(ROOT))
    return str(path)
