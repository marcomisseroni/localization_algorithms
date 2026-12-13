import tomllib
import numpy as np
import torch

from loss_test import BATCH, DEV, Data, ROOT, batch
from localization.cnn_attention import SELDNet
from training.train import frame_metrics, loss_fn

# Network, loss and metrics of the project after the change to the (x, y) output, hits moved to a random q with c in U(1400, 1800)

STEPS = 4000


def to_xy(y: torch.Tensor) -> torch.Tensor:
    return torch.cat([y[..., :1], y[..., 1:3] * y[..., 3:]], dim=-1)


tc, dc = (tomllib.load(open(ROOT / "configs" / f, "rb")) for f in ("train.toml", "default.toml"))
w, t = tc["window"], tc["training"]
tr, va = Data("training", w["window_stride"], True, w, dc), Data("validation", w["val_stride"], False, w, dc)
for seed in (0, 1):
    torch.manual_seed(seed)
    g, rng = torch.Generator(DEV).manual_seed(seed), np.random.default_rng(seed)
    model = SELDNet(4, t["dropout"]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    order, acc = np.array([], dtype=int), []
    for s in range(1, STEPS + 1):
        if(len(order) < BATCH):
            tr.d.make_windows()
            order = rng.permutation(len(tr.d))
        x, y = batch(tr, order[:BATCH], g, True)
        order = order[BATCH:]
        model.train()
        loss = loss_fn(model(x), to_xy(y), t["bce_weight"], t["mse_weight"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        acc.append(loss.item())
        if(s % 1000 == 0):
            model.eval()
            P, Y = [], []
            with torch.no_grad():
                for i in range(0, len(va.d), BATCH):
                    x, y = va.batch(np.arange(i, min(i + BATCH, len(va.d))), False, False, g)
                    P.append(model(x).cpu().numpy())
                    Y.append(to_xy(y).cpu().numpy())
            m = frame_metrics(np.concatenate(P), np.concatenate(Y), 0.5, w["dist_scale"])
            print(f"seed {seed} step {s} | train loss {np.mean(acc[-300:]):.3f} | val F1 {100 * m['val_f1']:.1f} % median error "
                  f"{m['val_median_error_m']:.2f} m angle {m['val_median_angle_deg']:.1f} deg", flush=True)
