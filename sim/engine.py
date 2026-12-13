"""
Propagation engine of the simulator.

Taken from selkd_simulator/engine.py of https://github.com/jjavierk/acustic-array-simulator.git
(commit 58592714ea34aa0ed022552dbe317572307c487c). Changes w.r.t. the original:
- the signals are not normalized: the amplitudes are the physical ones (1 / distance for every path),
  so they can be compared between recordings and datasets;
- removed what is not used by sim/simulate.py: array layouts, random source positions, test chirp,
  export to WAV/JSON (now in sim/simulate.py);
- minimum sample rate lowered from 8000 to 1000 Hz, for the 7680 Hz of the IMU;
- amplitude of every path refl^order * d^(-decay_exponent) * exp(-alpha * d) instead of refl^order / d
  (decay_exponent = 1, alpha = 0 give the original 1 / d; 0.5 is a wave spreading in the plane of a floor);
- optional frequency bands (band_edges): the source signal is split into complementary bands and every band
  propagates with its own speed and absorption (dispersive medium). Without bands the result is the original one.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import ceil, gcd
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.io import wavfile
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import fftconvolve, resample_poly


Model = Literal["free_field", "shoebox"]

TRANSITION_FRACTION = 0.25  # half width of the raised-cosine transition between two bands, as a fraction of the
                            # narrower of the two bands (<= 0.25: the two transitions of a band never overlap)
BAND_PAD_PERIODS = 4.0      # zero padding of the band split = BAND_PAD_PERIODS / (narrowest transition half width),
                            # so the ringing of the band filters does not wrap around (circular FFT)


@dataclass(frozen=True)
class SimulationConfig:
    sample_rate: int = 48_000
    speed_of_sound: float = 343.42
    model: Model = "free_field"
    room_dimensions: tuple[float, float, float] = (4.0, 3.0, 2.5)
    wall_absorption: float = 0.35
    reflection_order: int = 2
    fractional_filter_half_length: int = 24
    decay_exponent: float = 1.0                         # amplitude ~ d^(-decay_exponent): 1 sphere (air), 0.5 plane (floor)
    attenuation: float = 0.0                            # [1/m] absorption alpha, amplitude ~ exp(-alpha * d), without bands
    band_edges: tuple[float, ...] | None = None         # [Hz] K + 1 increasing edges of the bands; None = one band
                                                        # with speed_of_sound and attenuation
    band_speeds: tuple[float, ...] | None = None        # [m/s] K speeds, one per band (required with band_edges)
    band_attenuations: tuple[float, ...] | None = None  # [1/m] K absorptions; None = attenuation for every band
    sensor_delays: tuple[float, ...] | None = None      # [s] N extra delays, one per microphone (they can be negative), added to
                                                        # every path and band; None = no extra delay

    def validate(self) -> None:
        if self.sample_rate < 1_000:        # was 8000 (audio); the IMU of the floor sensors runs at 7680 Hz
            raise ValueError("Sample rate must be at least 1000 Hz")
        if self.speed_of_sound <= 0:
            raise ValueError("Speed of sound must be positive")
        if self.model not in ("free_field", "shoebox"):
            raise ValueError(f"Unknown acoustic model: {self.model}")
        if any(value <= 0 for value in self.room_dimensions):
            raise ValueError("All room dimensions must be positive")
        if not 0.0 <= self.wall_absorption <= 1.0:
            raise ValueError("Wall absorption must lie between 0 and 1")
        if not 0 <= self.reflection_order <= 8:
            raise ValueError("Reflection order must lie between 0 and 8")
        if self.fractional_filter_half_length < 4:
            raise ValueError("Fractional-delay half length must be at least 4")
        if self.decay_exponent < 0:
            raise ValueError("The decay exponent must not be negative")
        if self.attenuation < 0:
            raise ValueError("The attenuation must not be negative")
        if self.band_edges is not None:
            edges = np.asarray(self.band_edges, dtype=float)
            K = len(edges) - 1
            if K < 1 or np.any(np.diff(edges) <= 0):
                raise ValueError("band_edges must be at least 2 strictly increasing frequencies")
            if edges[0] <= 0 or edges[-1] >= self.sample_rate / 2:
                raise ValueError("band_edges must lie between 0 Hz and the Nyquist frequency")
            if self.band_speeds is None or len(self.band_speeds) != K or min(self.band_speeds) <= 0:
                raise ValueError(f"band_speeds must contain {K} positive speeds, one per band")
            if self.band_attenuations is not None and (len(self.band_attenuations) != K or min(self.band_attenuations) < 0):
                raise ValueError(f"band_attenuations must contain {K} non-negative values, one per band")

    def bands(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """
        Speed and absorption of every band: (speeds, attenuations), K values each (K = 1 without band_edges).
        """
        if self.band_edges is None:
            return (self.speed_of_sound,), (self.attenuation,)
        K = len(self.band_edges) - 1
        attenuations = self.band_attenuations if self.band_attenuations is not None else (self.attenuation,) * K
        return tuple(self.band_speeds), tuple(attenuations)


@dataclass
class SimulationResult:
    signals: np.ndarray                 # (L, N) physical amplitudes
    impulse_responses: np.ndarray       # (K, N, rir_length) one set per band, zero padded to the longest
    direct_distances_m: np.ndarray      # (N,)
    direct_arrival_seconds: np.ndarray  # (K, N) the arrival time depends on the speed of the band
    relative_arrival_seconds: np.ndarray    # (K, N)
    common_filter_latency_samples: int
    sample_rate: int


def load_mono_wav(path: str | Path, target_sample_rate: int) -> np.ndarray:
    source_rate, audio = wavfile.read(str(path))
    original_dtype = audio.dtype
    if audio.ndim == 2:
        audio = np.mean(_as_float(audio, original_dtype), axis=1)
    else:
        audio = _as_float(audio, original_dtype)
    if source_rate != target_sample_rate:
        divisor = gcd(int(source_rate), int(target_sample_rate))
        audio = resample_poly(audio, target_sample_rate // divisor, source_rate // divisor)
    return np.ascontiguousarray(audio, dtype=np.float64)


def _as_float(audio: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.floating):
        return audio.astype(np.float64)
    if dtype == np.uint8:
        return (audio.astype(np.float64) - 128.0) / 128.0
    info = np.iinfo(dtype)
    scale = float(max(abs(info.min), info.max))
    return audio.astype(np.float64) / scale


def _axis_images(source: float, length: float, max_order: int) -> list[tuple[float, int]]:
    extent = ceil(max_order / 2) + 1
    images: dict[tuple[int, int], tuple[float, int]] = {}
    for n in range(-extent, extent + 1):
        candidates = (
            (2.0 * n * length + source, 2 * abs(n)),
            (2.0 * n * length - source, abs(2 * n - 1)),
        )
        for family, (position, order) in enumerate(candidates):
            if order <= max_order:
                images[(n, family)] = (position, order)
    return list(images.values())


def _image_sources(
    source_xyz: np.ndarray, room_dimensions: tuple[float, float, float], max_order: int
) -> list[tuple[np.ndarray, int]]:
    axes = [
        _axis_images(float(source_xyz[axis]), room_dimensions[axis], max_order)
        for axis in range(3)
    ]
    images: list[tuple[np.ndarray, int]] = []
    for x_image, y_image, z_image in product(*axes):
        order = x_image[1] + y_image[1] + z_image[1]
        if order <= max_order:
            images.append(
                (np.array((x_image[0], y_image[0], z_image[0]), dtype=np.float64), order)
            )
    return images


def _fractional_kernel(offsets: np.ndarray, half_length: int) -> np.ndarray:
    normalized = offsets / half_length
    window = np.where(np.abs(normalized) < 1.0, 0.5 * (1.0 + np.cos(np.pi * normalized)), 0.0)
    kernel = np.sinc(offsets) * window
    total = np.sum(kernel)
    if abs(total) > 1e-12:
        kernel /= total
    return kernel


def _band_masks(n_fft: int, sample_rate: int, edges: np.ndarray) -> np.ndarray:
    """
    Gains (K, n_fft // 2 + 1) of K complementary bands on the frequencies of an rfft of n_fft samples: they sum to 1
    at every frequency, so the sum of the bands is the original signal. The bands are separated at the inner edges
    edges[1:-1] by raised-cosine transitions (half width TRANSITION_FRACTION * narrower adjacent band), smoother than
    a rectangular cut, which would ring over the whole signal. The outer edges only set the width of the first and
    last band: the content below edges[0] belongs to band 0, the content above edges[-1] to band K - 1.
    """
    f = np.fft.rfftfreq(n_fft, 1 / sample_rate)
    K = len(edges) - 1
    widths = np.diff(edges)
    steps = [np.ones_like(f)]                   # steps[i]: 0 below the inner edge i, 1 above it (steps[0] = 1)
    for i in range(1, K):
        h = TRANSITION_FRACTION * min(widths[i - 1], widths[i])
        x = np.clip((f - (edges[i] - h)) / (2 * h), 0.0, 1.0)
        steps.append(0.5 * (1 - np.cos(np.pi * x)))
    steps.append(np.zeros_like(f))
    return np.array([steps[k] - steps[k + 1] for k in range(K)])     # (K, F)


def _split_bands(audio: np.ndarray, sample_rate: int, edges: tuple[float, ...]) -> np.ndarray:
    """
    Split audio (L,) into K complementary bands (K, L), whose sum is audio (see _band_masks).
    The FFT is zero padded, so the ringing of the band filters before the start of the signal ends in the padding
    (cut away) instead of wrapping onto the end of the signal.
    """
    edges = np.asarray(edges, dtype=float)
    widths = np.diff(edges)
    if len(edges) > 2:
        h_min = TRANSITION_FRACTION * min(min(widths[i - 1], widths[i]) for i in range(1, len(edges) - 1))
    else:
        h_min = TRANSITION_FRACTION * widths[0]
    pad = int(np.ceil(BAND_PAD_PERIODS / h_min * sample_rate))
    n_fft = next_fast_len(len(audio) + pad)
    spectrum = rfft(audio, n_fft)                                       # (F,)
    masks = _band_masks(n_fft, sample_rate, edges)                      # (K, F)
    return irfft(masks * spectrum, n_fft, axis=-1)[:, :len(audio)]      # (K, L)


def _build_rirs(
    microphone_xyz: np.ndarray,
    source_xyz: np.ndarray,
    config: SimulationConfig,
    speed: float,
    attenuation: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Impulse responses (N, rir_length) of all the paths from the source to every microphone, for one band:
    delay d / speed (+ sensor_delays), amplitude refl^order * d^(-decay_exponent) * exp(-attenuation * d).
    """
    direct_distances = np.linalg.norm(microphone_xyz - source_xyz, axis=1)
    if np.any(direct_distances < 0.01):
        raise ValueError("The source must be at least 1 cm from every microphone")

    if config.model == "free_field":
        paths = [(source_xyz, 0)]
    else:
        paths = _image_sources(source_xyz, config.room_dimensions, config.reflection_order)

    reflection_coefficient = np.sqrt(1.0 - config.wall_absorption)
    half = config.fractional_filter_half_length
    extra = np.zeros(len(microphone_xyz)) if config.sensor_delays is None else np.asarray(config.sensor_delays, dtype=float)   # (N,) [s]
    if extra.shape != (len(microphone_xyz),):
        raise ValueError(f"sensor_delays must contain {len(microphone_xyz)} values, one per microphone")
    extra = extra - min(extra.min(), 0.0)       # only the differences matter: shifted so that no delay is negative
    path_data: list[list[tuple[float, float]]] = []
    maximum_delay = 0.0
    for mic_index, microphone in enumerate(microphone_xyz):
        microphone_paths: list[tuple[float, float]] = []
        for image_position, order in paths:
            distance = float(np.linalg.norm(microphone - image_position))
            if distance < 0.01:
                continue
            delay_samples = (distance / speed + extra[mic_index]) * config.sample_rate + half
            amplitude = (reflection_coefficient**order) * distance**(-config.decay_exponent) * np.exp(-attenuation * distance)
            microphone_paths.append((delay_samples, amplitude))
            maximum_delay = max(maximum_delay, delay_samples)
        path_data.append(microphone_paths)

    rir_length = int(np.ceil(maximum_delay)) + half + 2
    rirs = np.zeros((len(microphone_xyz), rir_length), dtype=np.float64)
    for mic_index, microphone_paths in enumerate(path_data):
        for delay_samples, amplitude in microphone_paths:
            left = int(np.floor(delay_samples)) - half + 1
            indices = np.arange(left, left + 2 * half, dtype=np.int64)
            valid = (indices >= 0) & (indices < rir_length)
            offsets = indices[valid].astype(np.float64) - delay_samples
            rirs[mic_index, indices[valid]] += amplitude * _fractional_kernel(offsets, half)

    direct_arrivals = direct_distances / speed + extra
    return rirs, direct_distances, direct_arrivals


def simulate(
    source_signal: np.ndarray,
    microphone_xyz: np.ndarray,
    source_xyz: np.ndarray,
    config: SimulationConfig,
) -> SimulationResult:
    config.validate()
    microphones = np.asarray(microphone_xyz, dtype=np.float64)
    source = np.asarray(source_xyz, dtype=np.float64)
    audio = np.asarray(source_signal, dtype=np.float64)
    if microphones.ndim != 2 or microphones.shape[1] != 3 or microphones.shape[0] < 1:
        raise ValueError("At least one microphone XYZ position is required")
    if source.shape != (3,):
        raise ValueError("Source position must contain X, Y, and Z")
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Source signal must be a non-empty mono array")
    if not np.all(np.isfinite(microphones)) or not np.all(np.isfinite(source)):
        raise ValueError("Geometry contains a non-finite value")
    if config.model == "shoebox":
        room = np.asarray(config.room_dimensions)
        if np.any(source <= 0) or np.any(source >= room):
            raise ValueError("The source must lie strictly inside the room")
        if np.any(microphones <= 0) or np.any(microphones >= room):
            raise ValueError("Every microphone must lie strictly inside the room")

    speeds, attenuations = config.bands()
    if config.band_edges is None:
        band_signals = audio[np.newaxis, :]                                     # (1, L) no split: original engine
    else:
        band_signals = _split_bands(audio, config.sample_rate, config.band_edges)   # (K, L)

    # Every band propagates with its own speed and absorption, the microphone signal is the sum of the bands
    band_rirs = []
    band_arrivals = []
    band_recordings = []
    for band, speed, attenuation in zip(band_signals, speeds, attenuations):
        rirs, distances, arrivals = _build_rirs(microphones, source, config, speed, attenuation)
        band_rirs.append(rirs)
        band_arrivals.append(arrivals)
        # No normalization: physical amplitudes
        band_recordings.append(np.vstack([fftconvolve(band, rir, mode="full") for rir in rirs]).T)    # (L_k, N)

    length = max(r.shape[0] for r in band_recordings)       # the slowest band has the longest RIR
    recordings = np.zeros((length, microphones.shape[0]))
    for r in band_recordings:
        recordings[:r.shape[0]] += r
    rir_length = max(r.shape[1] for r in band_rirs)
    impulse_responses = np.array([np.pad(r, ((0, 0), (0, rir_length - r.shape[1]))) for r in band_rirs])  # (K, N, R)
    arrivals = np.array(band_arrivals)                                          # (K, N)
    relative = arrivals - np.min(arrivals, axis=1, keepdims=True)
    return SimulationResult(
        signals=recordings,
        impulse_responses=impulse_responses,
        direct_distances_m=distances,
        direct_arrival_seconds=arrivals,
        relative_arrival_seconds=relative,
        common_filter_latency_samples=config.fractional_filter_half_length,
        sample_rate=config.sample_rate,
    )
