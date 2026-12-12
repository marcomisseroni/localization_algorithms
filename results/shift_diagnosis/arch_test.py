import sys
import time
import tomllib
import numpy as np
import torch

from pathlib import Path
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from localization.cnn_attention import SELDNet, Attention
from training.loader import FootstepDataset
from training.train import loss_fn

# Why does the network not learn from the shifted windows (run A, q in the whole square, gain +-15 dB)? Same data, loss and
# optimizer, different input / first layers. Windows are shifted on the GPU (same formula of FootstepDataset.shift_source).
#   current     : SELDNet on the waveform (max of the window = 1)
#   current_env : SELDNet on the log envelope, normalized per channel (the gain disappears)
#   wide_env    : log envelope + first kernel of 65 samples over the 4 channels, time step 2 samples until the max over the
#                 frame, then the same attention and output layers
# Metrics: real validation windows; validation hits moved to random q (many positions); the same with the channels
# shifted at random by +-40 samples (delays destroyed).

EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 60
BATCH = 128
V = 1593.0
GAIN_DB = 15.0
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class LogEnv(nn.Module):
    """
    (B, N, L) -> log of the smoothed power, zero mean and unit variance per channel.
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = torch.log(nn.functional.avg_pool1d(x ** 2, 5, 1, 2) + 1e-14)
        return (e - e.mean(-1, keepdim=True)) / (e.std(-1, keepdim=True) + 1e-6)


class WideNet(nn.Module):
    def __init__(self, n: int, dropout: float):
        super().__init__()
        self.env = LogEnv()
        self.conv = nn.Sequential(
            nn.Conv1d(n, 128, 65, stride=2, padding=32), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, 9, padding=4), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(1200), nn.Dropout(dropout))                               # (B, 128, T)
        self.att = nn.Sequential(*[Attention(128, 8, dropout) for _ in range(4)])
        self.fc = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(self.att(self.conv(self.env(x)).transpose(1, 2)))             # (B, T, 4)
        return torch.cat([x[..., :1], torch.tanh(x[..., 1:3]), nn.functional.softplus(x[..., 3:])], dim=-1)


def move(x: torch.Tensor, delay: torch.Tensor) -> torch.Tensor:
    """
    Window x (B, N, L) with channel delays (B, N) in samples, zero padded by 256 samples.
    """
    x = nn.functional.pad(x, (256, 256))
    f = torch.fft.rfftfreq(x.shape[-1], device=x.device)
    return torch.fft.irfft(torch.fft.rfft(x) * torch.exp(-2j * np.pi * f * delay[..., None]), x.shape[-1])[..., 256:-256]


class Data:
    def __init__(self, split: str, stride: int, offset: bool, w: dict, dc: dict):
        self.d = FootstepDataset(ROOT / "data" / split / "hammer", w["input_size"], stride, w["dist_scale"], 5, dc,
                                 random_offset=offset, seed=0)
        self.sig = [np.load(self.d.cache_dir / f"{n}_signal.npy") for n in self.d.rec_names]
        self.S = torch.tensor(self.d.sensor_pos, dtype=torch.float32, device=DEV)
        self.scale = w["dist_scale"]

    def windows(self, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        X, A, P = [], [], []
        for k in idx:
            r, st = self.d.windows[k]
            X.append(self.sig[r][:, st:st + self.d.input_size])
            t = (self.d.arrivals[r] - st) // self.d.frame_size
            a = np.zeros(5)
            a[t[(t >= 0) & (t < 5)]] = 1
            A.append(a)
            P.append(self.d.source_pos[r])
        return (torch.tensor(np.stack(X), device=DEV), torch.tensor(np.array(A), dtype=torch.float32, device=DEV),
                torch.tensor(np.array(P), dtype=torch.float32, device=DEV))

    def batch(self, idx: np.ndarray, shift: bool, gain: bool, g: torch.Generator, destroy: int = 0):
        x, act, p = self.windows(idx)
        delay = torch.zeros(x.shape[:2], device=DEV)
        if(shift):
            q = torch.rand(p.shape, device=DEV, generator=g) * 4
            delay = (torch.cdist(q, self.S) - torch.cdist(p, self.S)) / V * 7680
            delay = delay - delay.mean(1, keepdim=True)
            p = q
        if(destroy):
            delay = delay + torch.randint(-destroy, destroy + 1, delay.shape, device=DEV, generator=g)
        if(shift or destroy):
            x = move(x, delay)
        if(gain):
            x = x * 10 ** ((torch.rand(delay.shape, device=DEV, generator=g) * 2 - 1) * GAIN_DB / 20)[..., None]
        x = x / x.abs().amax((1, 2), keepdim=True)
        rel = p - self.S.mean(0)
        dist = rel.norm(dim=1, keepdim=True)
        t = torch.cat([rel / dist.clamp(min=1e-6), dist / self.scale], 1)[:, None] * act[..., None]       # (B, T, 3)
        return x, torch.cat([act[..., None], t], -1)


def error(model: nn.Module, data: Data, g: torch.Generator, **kw) -> float:
    model.eval()
    e = []
    with torch.no_grad():
        for i in range(0, len(data.d), BATCH):
            x, y = data.batch(np.arange(i, min(i + BATCH, len(data.d))), gain=False, g=g, **kw)
            o = model(x)
            m = y[..., 0] > 0.5
            u = o[..., 1:3] / (o[..., 1:3].norm(dim=-1, keepdim=True) + 1e-8) * o[..., 3:]
            e.append(((u - y[..., 1:3] * y[..., 3:]).norm(dim=-1)[m] * data.scale).cpu())
    return float(torch.cat(e).median())


def main() -> None:
    tc, dc = (tomllib.load(open(ROOT / "configs" / f, "rb")) for f in ("train.toml", "default.toml"))
    w, t = tc["window"], tc["training"]
    tr, va = Data("training", w["window_stride"], True, w, dc), Data("validation", w["val_stride"], False, w, dc)
    for name in sys.argv[1].split(","):
        torch.manual_seed(0)
        g = torch.Generator(DEV).manual_seed(0)
        model = {"current": lambda: SELDNet(4, t["dropout"]),
                 "current_env": lambda: nn.Sequential(LogEnv(), SELDNet(4, t["dropout"])),
                 "wide_env": lambda: WideNet(4, t["dropout"])}[name]().to(DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        rng, t0 = np.random.default_rng(0), time.time()
        for ep in range(EPOCHS):
            model.train()
            tr.d.make_windows()
            order, loss_sum, n = rng.permutation(len(tr.d)), 0.0, 0
            for i in range(0, len(order), BATCH):
                x, y = tr.batch(order[i:i + BATCH], True, True, g)
                loss = loss_fn(model(x), y, t["bce_weight"], t["mse_weight"])
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_sum, n = loss_sum + loss.item(), n + 1
            if((ep + 1) % 10 == 0 or ep == 0):
                ge = torch.Generator(DEV).manual_seed(1)
                print(f"{name:<12} epoch {ep + 1:3d} train loss {loss_sum / n:.3f} | val real {error(model, va, ge, shift=False):.2f} m | "
                      f"val moved {error(model, va, ge, shift=True):.2f} m | val real, delays destroyed "
                      f"{error(model, va, ge, shift=False, destroy=40):.2f} m | {time.time() - t0:.0f} s", flush=True)


if(__name__ == "__main__"):
    main()
