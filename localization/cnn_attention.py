import tomllib
import numpy as np
import torch
import math

from scipy.ndimage import uniform_filter1d
from scipy import signal as sps
from localization.base import Localizer
from typing import override
from torch import nn
from pathlib import Path

ROOT = Path(__file__).parent.parent
CONF_PATH = ROOT / "configs" / "default.toml"

ENERGY_BANDS = 8            # bands of the energy branch, log spaced inside the band of default.toml
ENERGY_HIDDEN = 32          # outputs of the MLP of the energy branch, concatenated to the 128 features of every frame

def load_conf(conf_path: Path) -> dict:
    """
    Load default.toml file.
    """
    with open(conf_path, "rb") as f:
        data = tomllib.load(f)
    return data

def band_limits(conf: dict) -> np.ndarray:
    """
    Returns the ENERGY_BANDS + 1 edges [Hz] of the bands, log spaced in the band of default.toml: band i goes from
    bands[i] to bands[i + 1].
    """
    start = conf["band"]["low_cutoff"]
    stop = conf["band"]["high_cutoff"]
    bands = np.geomspace(start, stop, ENERGY_BANDS + 1)     # (ENERGY_BANDS + 1,)
    return bands

def create_filters(bands: np.ndarray, conf: dict, fs: int) -> list[np.ndarray]:
    """
    Creates one causal Butterworth band-pass (order of default.toml, second-order sections) for each band between
    consecutive edges of bands.
    """
    filters = []
    for i in range(len(bands) - 1):
        filters.append(sps.butter(conf["band"]["filter_order"], [bands[i], bands[i + 1]], btype="bandpass", fs=fs,
                                  output="sos"))
    return filters

def band_energies(x: np.ndarray, sos: list[np.ndarray], frame: int) -> np.ndarray:
    """
    Input of the energy branch for one window x (N, L) of the signal, before normalize_input: for every frame of
    frame samples, every sensor and every band, log10 of the mean energy (causal filter on the window), minus the
    mean over the sensors band by band, so only the ratios between the sensors are kept.
    Returns (T, bands * N) float32, T = L // frame.
    """
    x = np.asarray(x, dtype=np.float64)
    n_sensors = x.shape[0]
    T = x.shape[1] // frame
    y = np.stack([sps.sosfilt(s, x, axis=1) for s in sos])                     # (bands, N, L)
    y = y[:, :, :T * frame].reshape(len(sos), n_sensors, T, frame)              # (bands, N, T, frame)
    e = np.log10(np.mean(y ** 2, axis=3) + 1e-20)                               # (bands, N, T)
    e -= np.mean(e, axis=1, keepdims=True)                                      # (bands, N, T) ratios between sensors
    return e.transpose(2, 0, 1).reshape(T, -1).astype(np.float32)              # (T, bands * N)


class ConvBlock(nn.Module):
    """
    Convolutional block at the beginning, repeated 4 times.
    """
    def __init__(self, in_size: int, out_conv_size: int, pooling_size: int, stride: int, kernel_size: int, alpha: float, p_drop: float):
        super().__init__()

        self.cv = nn.Conv1d(in_size, out_conv_size, kernel_size, stride, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_conv_size)
        self.mp = nn.MaxPool1d(pooling_size)
        self.drop = nn.Dropout(p_drop)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(out_conv_size, int(out_conv_size * alpha))
        self.fc2 = nn.Linear(int(out_conv_size * alpha), out_conv_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_size, L)
        x = self.cv(x)                              # (B, out_conv_size, ceil(L / stride))  [kernel_size odd]
        x = torch.relu(self.bn(x))                  # (B, out_conv_size, ceil(L / stride))
        x = self.mp(x)                              # (B, out_conv_size, L')  L' = floor(ceil(L / stride) / pooling_size)
        drop = self.drop(x)                         # (B, out_conv_size, L')
        x = self.gap(drop).squeeze(-1)              # (B, out_conv_size)
        x = torch.relu(self.fc1(x))                 # (B, int(out_conv_size * alpha))
        x = torch.sigmoid(self.fc2(x))              # (B, out_conv_size)
        return drop * x.unsqueeze(-1)               # (B, out_conv_size, L')

class Attention(nn.Module):
    """
    Block composed by multi-head attention and add plus layer norm.
    p_drop: dropout of the attention weights (nn.MultiheadAttention), not of its output.
    """
    def __init__(self, att_size: int, num_heads: int, p_drop: float):
        super().__init__()

        self.at = nn.MultiheadAttention(embed_dim=att_size, num_heads=num_heads, batch_first=True, dropout=p_drop)
        self.ln = nn.LayerNorm(att_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, att_size)
        at = self.at(x, x, x)[0]        # (B, T, att_size)  self-attention, [1] are the attention weights
        x = self.ln(x + at)             # (B, T, att_size)
        return x

def init_weights(layer: nn.Module) -> None:
    """
    Weight initialization of one layer, applied to every layer of the network with apply().
    Conv1d and Linear: weights and bias uniform in +-1 / sqrt(fan_in), the PyTorch default.
    The other layers (BatchNorm, LayerNorm, the projections of MultiheadAttention) keep their default.
    """
    if(isinstance(layer, nn.Conv1d)):
        fan_in = layer.in_channels * layer.kernel_size[0]
    elif(isinstance(layer, nn.Linear)):
        fan_in = layer.in_features
    else:
        return
    bound = 1 / math.sqrt(fan_in)
    nn.init.uniform_(layer.weight, -bound, bound)
    nn.init.uniform_(layer.bias, -bound, bound)

class SELDNet(nn.Module):
    """
    Network class used by the localizer.
    dropout: probability of the dropout of the conv blocks and of the attention weights, set by train.py from
    train.toml. It acts only in training (off in eval()), so the default is enough for inference.
    output: what the network gives for every frame besides the detection logit
    - "xy": position of the source from the array centre, divided by dist_scale -> (logit, x, y)
    - "polar": direction and distance -> (logit, dx, dy, d), only to load the checkpoints trained before "xy". The position
      d * direction has no gradient on the direction when d = 0: with the moved hits the training stopped there, always
      answering the centre.
    n_energy: number of band energies per frame (sensors x bands, see band_energies), 0 = no energy branch. With the
    branch, the energies of every frame go through energy_block (n_energy -> ENERGY_HIDDEN, ReLU), whose output is
    concatenated to the 128 features of the frame after att_blocks, before fc_block. Without it the network is the one
    of before, with the same names of the weights, so the old checkpoints are read and give the same estimates.
    frozen_cnn: set by train.py when conv_blocks and att_blocks come from a trained checkpoint and are not trained:
    they stay in eval() also in train() (BatchNorm statistics and dropout fixed), only energy_block and fc_block learn.
    """
    def __init__(self, in_size: int, dropout: float = 0.05, output: str = "xy", n_energy: int = 0):
        super().__init__()
        if(output not in ("xy", "polar")):
            raise ValueError(f"Unknown output {output}: xy or polar")
        self.n_energy = n_energy
        self.frozen_cnn = False
        self.output = output
        # (out_ch, pool, stride, kernel), output shape of each block for input (B, in_size, L)
        CONV_PARAMS = [
            (8, 5, 2, 5),       # (B, 8, ~L / 10)
            (32, 4, 2, 5),      # (B, 32, ~L / 80)
            (128, 6, 1, 5),     # (B, 128, ~L / 480)
            (128, 5, 1, 5),     # (B, 128, ~L / 2400)
        ]
        blocks = []
        ch = in_size
        for out_ch, pool, stride, kernel in CONV_PARAMS:
            blocks.append(ConvBlock(in_size=ch, out_conv_size=out_ch, pooling_size=pool, stride=stride,
                                    kernel_size=kernel, alpha=1, p_drop=dropout))
            ch = out_ch
        self.conv_blocks = nn.Sequential(*blocks)
        
        blocks = []
        for i in range(4):
            blocks.append(Attention(128, 8, dropout))
        self.att_blocks = nn.Sequential(*blocks)

        blocks = []
        if(self.n_energy > 0):
            self.energy_block = nn.Sequential(nn.Linear(n_energy, ENERGY_HIDDEN), nn.ReLU())
            blocks.append(nn.Linear(128 + ENERGY_HIDDEN, 128))
        else:
            blocks.append(nn.Linear(128, 128))
        blocks.append(nn.ReLU())
        blocks.append(nn.Linear(128, 3 if output == "xy" else 4))
        self.fc_block = nn.Sequential(*blocks)
        self.apply(init_weights)
    
    def train(self, mode: bool = True) -> "SELDNet":
        """
        As nn.Module.train (eval() calls train(False)), but with frozen_cnn conv_blocks and att_blocks stay in eval():
        BatchNorm keeps the statistics of the trained CNN and the dropout stays off while the rest is trained.
        """
        super().train(mode)
        if(self.frozen_cnn):
            self.conv_blocks.eval()
            self.att_blocks.eval()
        return self

    def forward(self, x: torch.Tensor, energy: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, in_size, L)  energy: (B, T, n_energy), only with the energy branch (ignored without it)
        x = self.conv_blocks(x)     # (B, 128, ~L / 2400)
        x = x.transpose(1, 2)       # (B, T, 128)  T = ~L / 2400
        x = self.att_blocks(x)      # (B, T, 128)
        if(self.n_energy > 0):
            # One energy vector per frame of the CNN: missing or shifted frames would be concatenated silently
            if(energy is None or energy.shape[1] != x.shape[1]):
                got = None if energy is None else tuple(energy.shape)
                raise ValueError(f"The network has the energy branch: energies (B, {x.shape[1]}, {self.n_energy}) needed, got {got}")
            x = torch.cat([x, self.energy_block(energy)], dim=-1)     # (B, T, 128 + ENERGY_HIDDEN)
        x = self.fc_block(x)        # (B, T, 3)  (B, T, 4) with output "polar"
        logit = x[:, :, 0:1]            # (B, T, 1)  detection logit, no activation: sigmoid in the loss / inference
        if(self.output == "xy"):
            xy = torch.tanh(x[:, :, 1:3])   # (B, T, 2)  position from the array centre / dist_scale
            return torch.cat([logit, xy], dim=-1)  # (B, T, 3)
        x1 = torch.tanh(x[:, :, 1:3])   # (B, T, 2)  direction (dx, dy), only its orientation is used
        x2 = nn.functional.softplus(x[:, :, 3:])    # (B, T, 1)  distance
        return torch.cat([logit, x1, x2], dim=-1)  # (B, T, 4)

    def model_size(self) -> int:
        """
        Returns the size of the model in terms of trainable parameters.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class CNNAttention(Localizer):
    """
    Neural network-based localization.
    The dimension of the output is (B, T, 3) where:
    B is the batch,
    T is the number of temporal frames, each one covering ~2400 input samples (~150 ms at 16 kHz),
    3 is the estimate: (logit, x, y), the logit is the detector: if sigmoid(logit) > det_thr an event is
    detected; (x, y) is the position of the source from the center of mass of the array, divided by dist_scale.
    The checkpoints without the field "output" (trained before) give (logit, dx, dy, d), direction and distance: the
    format is read from the checkpoint, so they can still be evaluated.
    weights_dir: folder (relative to the project root) with the checkpoints written by training/train.py, one per
    sensor configuration. The network does not receive the sensor positions, so the checkpoint used is the one
    trained with the same sensor positions of the data. It contains the weights and the conditions of the training
    (number of sensors, fs, filter, input_size, dist_scale), that must be the same used here.
    checkpoint_name: configuration of the training (e.g. sq4x4dist_10db), chooses <checkpoint_name>.pt when more
    than one checkpoint has the same sensor positions and band (e.g. speed profile and speed distribution).
    Checkpoints with "energy_branch" true get also the band energies of every block (band_energies, computed before
    normalize_input with the band of the checkpoint), as in training.
    """
    def __init__(self, sensor_pos: np.ndarray, fs: int, c: float | None, pre_margin: int,
                 room_dim: list[float], low_cutoff: float, high_cutoff: float, det_thr: float, weights_dir: str,
                 checkpoint_name: str | None = None):
        super().__init__(sensor_pos, fs, c, pre_margin, room_dim, low_cutoff, high_cutoff)
        self.device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
        weights_path = find_checkpoint(ROOT / weights_dir, self.sensor_pos, low_cutoff, high_cutoff, checkpoint_name)
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        band = checkpoint["data_params"]["band"]
        if(checkpoint["N"] != self.N):
            raise ValueError(f"The network is trained with {checkpoint['N']} sensors, the array has {self.N}")
        if(checkpoint["fs"] != self.fs):
            raise ValueError(f"The network is trained with fs = {checkpoint['fs']} Hz, the data has fs = {self.fs} Hz")
        if(band["low_cutoff"] != low_cutoff or band["high_cutoff"] != high_cutoff):
            raise ValueError(f"The network is trained with the band [{band['low_cutoff']}, {band['high_cutoff']}] Hz, "
                             f"the data is filtered in [{low_cutoff}, {high_cutoff}] Hz")
        self.input_size = checkpoint["input_size"]
        self.input_norm = checkpoint.get("input_norm")
        if(self.input_norm not in ("log_env", "max_abs")):
            raise ValueError("Error: input norm not valid")
        self.dist_scale = checkpoint["dist_scale"]
        self.output = checkpoint.get("output", "polar")         # checkpoints before "xy" do not have this field
        self.energy_branch = checkpoint.get("energy_branch", False)    # checkpoints before the branch do not have it
        if(self.energy_branch):
            # Same filters of the training: bands and filter order of the band saved in the checkpoint
            self.energy_sos = create_filters(band_limits(checkpoint["data_params"]), checkpoint["data_params"], self.fs)
            self.frame_size = self.input_size // checkpoint["T"]    # samples of one output frame, frame of the energies
        n_energy = self.N * ENERGY_BANDS if self.energy_branch else 0
        self.model = SELDNet(self.N, output=self.output, n_energy=n_energy).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.block = None
        self.energies = None
        self.det_thr = det_thr
        self.arr_center = self.sensor_pos.mean(axis=0)[0:2]

    @override 
    def load_block_from_det(self, block: np.ndarray) -> np.ndarray | None:
        # block: (N, L), L must be the input_size used in the training
        if(block.shape[0] != self.N or block.shape[1] != self.input_size):
            print(f"Error: wrong dimension of the block {block.shape}, expected ({self.N}, {self.input_size})")
            return None
        self.energies = None
        if(self.energy_branch):                                 # before the normalization, as in training
            e = band_energies(block, self.energy_sos, self.frame_size)              # (T, N * bands)
            self.energies = torch.from_numpy(e).unsqueeze(0).to(self.device)        # (1, T, N * bands)
        block = normalize_input(block, self.input_norm)        # (N, L)  same normalization of the training
        block = torch.from_numpy(block).float().unsqueeze(0)    # (1, N, L)
        block = block.to(self.device)
        self.block = block                                      # (1, N, L)
        return self.estimate()

    @override
    def reset(self) -> None:
        self.block = None
        self.energies = None

    @override
    def estimate(self) -> np.ndarray | None:
        if(self.block is None):
            return None
        with torch.no_grad():
            y = self.model(self.block, self.energies)           # energies None without the energy branch
        y = y.cpu().numpy()
        decode = decode_pos if self.output == "xy" else decode_polar
        median_estimates = []
        for b in range(y.shape[0]):
            estimates = []
            for t in range(y.shape[1]):
                p = 1 / (1 + math.exp(-y[b, t, 0]))
                if(p > self.det_thr):
                    estimates.append(decode(y[b, t, 1:], self.arr_center, self.dist_scale))
            if(len(estimates) > 0):
                median_estimates.append(np.median(estimates, axis=0))

        est = np.array(median_estimates)
        if(len(est) == 0):
            est = None
        return est

INPUT_NORM = "log_env"      # normalization of the input of the network, saved in the checkpoint by training/train.py

def normalize_input(x: np.ndarray, mode: str = INPUT_NORM) -> np.ndarray:
    """
    Normalization of one input window of the network (N, L), the same in training and inference: the window is
    divided by its maximum absolute value over all the sensors, so the ratios between the sensors are kept.
    The physical amplitude changes by orders of magnitude with the distance of the source, and without this the
    validation of the network is unstable. It uses only the window, so it can be applied in real time.
    """
    x = x / max(float(np.max(np.abs(x))), 1e-12)
    if(mode == "max_abs"):
        return x
    x = x**2
    x = uniform_filter1d(x, axis=1, mode="constant", size=5)
    x = np.log(x + 1e-14)
    return (x - np.mean(x, axis=1, keepdims=True)) / (np.std(x, axis=1, keepdims=True) + 1e-6)

_CHECKPOINT_SENSORS = {}    # weights_dir -> list of (checkpoint path, sensor positions, band), read once per folder

def find_checkpoint(weights_dir: Path, sensor_pos: np.ndarray, low_cutoff: float, high_cutoff: float,
                    name: str | None = None) -> Path:
    """
    Checkpoint of weights_dir trained with the given sensor positions (N, 3) and band [low_cutoff, high_cutoff] Hz:
    with the same array, the band tells apart networks trained on different simulations (e.g. constant speed and
    speed profile). If more than one matches, name (the configuration, e.g. the name of the dataset folder) chooses
    <name>.pt among them; otherwise it is an error, so that a network is never chosen by the order of the files.
    Positions and band of every checkpoint are read only the first time, since a localizer is built for every recording.
    """
    if(weights_dir not in _CHECKPOINT_SENSORS):
        found = []
        for path in sorted(weights_dir.glob("*.pt")):
            if(path.name.endswith(".tmp.pt")):
                continue                                    # interrupted training
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if("sensor_pos" in checkpoint):                 # checkpoints of old trainings have no sensor positions
                band = checkpoint["data_params"]["band"]
                found.append((path, np.array(checkpoint["sensor_pos"]), (band["low_cutoff"], band["high_cutoff"])))
        _CHECKPOINT_SENSORS[weights_dir] = found
    matches = [path for path, pos, band in _CHECKPOINT_SENSORS[weights_dir]
               if pos.shape == sensor_pos.shape and np.allclose(pos, sensor_pos, atol=1e-6)
               and band == (low_cutoff, high_cutoff)]
    if(len(matches) > 1):
        named = [p for p in matches if p.stem == name]
        if(len(named) == 1):
            return named[0]
        raise ValueError(f"More than one checkpoint in {weights_dir} with the same sensor positions and band "
                         f"[{low_cutoff}, {high_cutoff}] Hz: {[p.name for p in matches]}, and none is named "
                         f"{name}.pt: name the dataset folder as the configuration of the training")
    if(not matches):
        raise FileNotFoundError(f"No checkpoint in {weights_dir} trained with the sensor positions "
                                f"{sensor_pos.tolist()} and the band [{low_cutoff}, {high_cutoff}] Hz")
    return matches[0]

def encode_pos(pos: np.ndarray, event_det: bool, arr_center: np.ndarray, scale: float) -> np.ndarray:
    """
    Converts the position (x, y) [m] into the target of the network: position from the array centre divided by scale,
    (0, 0) if there is no event. scale must be larger than the largest coordinate from the centre (tanh output).
    """
    return (pos - arr_center) / scale * event_det

def decode_pos(xy: np.ndarray, arr_center: np.ndarray, scale: float) -> np.ndarray:
    """
    Inverse of encode_pos: output (x, y) of the network -> position [m].
    """
    return np.array(xy * scale + arr_center)

def decode_polar(pos_vec: np.ndarray, arr_center: np.ndarray, scale: float) -> np.ndarray:
    """
    Output (dx, dy, d) of the networks with output "polar" -> position [m].
    """
    unit_vec = np.array([pos_vec[0], pos_vec[1]]) / np.linalg.norm(pos_vec[0:2])
    return np.array(unit_vec * pos_vec[2] * scale + arr_center)
