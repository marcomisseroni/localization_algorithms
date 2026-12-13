import sys
import time
import tomllib
import numpy as np
import torch

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "results/shift_diagnosis")]
ARGV, sys.argv = sys.argv, sys.argv[:1]             # arch_test reads sys.argv when imported
from arch_test import BATCH, DEV, GAIN_DB, Data, error, move
sys.argv = ARGV
from localization.cnn_attention import SELDNet
from training.train import loss_fn

# Is the network of the project (unchanged) stuck on the centre because of the loss? Real training hits moved on the GPU to a
# random q with a speed per window (as hammer_x100 / hammer_x100_cdist), gain +-15 dB, many steps (1134 = one epoch of x100).
#   current     : loss of training/train.py
#   direction   : current + DIR_W * squared error between (dx, dy) and the true unit vector (gradient also when d = 0)
#   xy          : the two outputs (dx, dy) are read directly as the position (x, y) / dist_scale from the centre, d is not used;
#                 loss = Euclidean error of the position, the same idea of the current loss without the product
#   separate    : no product: squared error on (dx, dy) + squared error on d (+ detection)
# Usage: loss_test.py <steps> <variant,loss,...> <seeds> <fixed|cdist> [lr] [first seed]

DIR_W = 0.2
V0 = 1593.0


def batch(tr: Data, idx: np.ndarray, g: torch.Generator, cdist: bool) -> tuple[torch.Tensor, torch.Tensor]:
    x, act, p = tr.windows(idx)
    q = torch.rand(p.shape, device=DEV, generator=g) * 4
    c = 1400 + 400 * torch.rand((len(p), 1), device=DEV, generator=g) if cdist else V0
    delay = (torch.cdist(q, tr.S) / c - torch.cdist(p, tr.S) / V0) * 7680
    x = move(x, delay - delay.mean(1, keepdim=True))
    x = x * 10 ** ((torch.rand(delay.shape, device=DEV, generator=g) * 2 - 1) * GAIN_DB / 20)[..., None]
    x = x / x.abs().amax((1, 2), keepdim=True)
    rel = q - tr.S.mean(0)
    d = rel.norm(dim=1, keepdim=True)
    t = torch.cat([rel / d.clamp(min=1e-6), d / tr.scale], 1)[:, None] * act[..., None]
    return x, torch.cat([act[..., None], t], -1)


class XY(torch.nn.Module):
    """
    SELDNet whose outputs 1, 2 are the position: returned as (logit, unit vector, length), so that d * unit vector = (x, y)
    in loss_fn and error, with the gradient of (x, y).
    """
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o = self.net(x)
        r = torch.sqrt((o[..., 1:3] ** 2).sum(-1, keepdim=True) + 1e-12)
        return torch.cat([o[..., :1], o[..., 1:3] / r, r], dim=-1)


def total_loss(name: str, o: torch.Tensor, y: torch.Tensor, bw: float, mw: float) -> torch.Tensor:
    m = y[..., 0] > 0.5
    direction = ((o[..., 1:3] - y[..., 1:3])[m] ** 2).sum(-1).mean()
    if(name in ("current", "xy")):
        return loss_fn(o, y, bw, mw)
    if(name == "direction"):
        return loss_fn(o, y, bw, mw) + DIR_W * direction
    if(name == "separate"):
        bce = torch.nn.functional.binary_cross_entropy_with_logits(o[..., 0], y[..., 0])
        return bw * bce + mw * (direction + ((o[..., 3] - y[..., 3])[m] ** 2).mean())
    raise ValueError(name)


def main() -> None:
    steps, names, seeds, mode = int(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3]), sys.argv[4]
    tc, dc = (tomllib.load(open(ROOT / "configs" / f, "rb")) for f in ("train.toml", "default.toml"))
    w, t = tc["window"], tc["training"]
    lr = float(sys.argv[5]) if len(sys.argv) > 5 else t["lr"]
    first = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    tr, va = Data("training", w["window_stride"], True, w, dc), Data("validation", w["val_stride"], False, w, dc)
    for name in names:
        for seed in range(first, first + seeds):
            torch.manual_seed(seed)
            g, rng, t0 = torch.Generator(DEV).manual_seed(seed), np.random.default_rng(seed), time.time()
            model = SELDNet(4, t["dropout"]).to(DEV)
            model = XY(model) if name == "xy" else model
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=t["weight_decay"])
            order, acc = np.array([], dtype=int), []
            for s in range(1, steps + 1):
                if(len(order) < BATCH):
                    tr.d.make_windows()
                    order = rng.permutation(len(tr.d))
                x, y = batch(tr, order[:BATCH], g, mode == "cdist")
                order = order[BATCH:]
                model.train()
                o = model(x)
                loss = total_loss(name, o, y, t["bce_weight"], t["mse_weight"])
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    m = y[..., 0] > 0.5
                    acc.append((loss_fn(o, y, t["bce_weight"], t["mse_weight"]).item(), o[..., 3][m].mean().item() * tr.scale))
                if(s % (steps // 5) == 0):
                    a = np.mean(acc[-300:], axis=0)
                    ge = torch.Generator(DEV).manual_seed(1)
                    print(f"{name:<10} {mode} lr {lr:g} seed {seed} step {s:5d} | project loss (train) {a[0]:.3f} | mean estimated distance "
                          f"{a[1]:.2f} m | val real {error(model, va, ge, shift=False):.2f} m | {time.time() - t0:.0f} s", flush=True)


if(__name__ == "__main__"):
    main()
