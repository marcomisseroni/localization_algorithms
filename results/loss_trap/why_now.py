import sys
import tomllib
import numpy as np
import torch

from loss_test import BATCH, DEV, Data, ROOT, batch
from localization.cnn_attention import SELDNet
from training.train import loss_fn

# Current network and current loss: estimated distance and direction error during the first steps, with the real hits (not
# moved) and with the hits moved to a random q. Training windows, gain +-15 dB in both.

STEPS, EVERY = 1500, 150


def main() -> None:
    tc, dc = (tomllib.load(open(ROOT / "configs" / f, "rb")) for f in ("train.toml", "default.toml"))
    w, t = tc["window"], tc["training"]
    tr = Data("training", w["window_stride"], True, w, dc)
    for moved in (False, True):
        for seed in (0, 1):
            torch.manual_seed(seed)
            g, rng = torch.Generator(DEV).manual_seed(seed), np.random.default_rng(seed)
            model = SELDNet(4, t["dropout"]).to(DEV)
            opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
            order, acc, out = np.array([], dtype=int), [], []
            for s in range(1, STEPS + 1):
                if(len(order) < BATCH):
                    tr.d.make_windows()
                    order = rng.permutation(len(tr.d))
                x, y = batch(tr, order[:BATCH], g, False) if moved else tr.batch(order[:BATCH], False, True, g)
                order = order[BATCH:]
                o = model(x)
                loss = loss_fn(o, y, t["bce_weight"], t["mse_weight"])
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    m = (y[..., 0] > 0.5) & (y[..., 3] > 0.05)
                    u = torch.nn.functional.normalize(o[..., 1:3][m], dim=-1)
                    ang = torch.rad2deg(torch.arccos((u * y[..., 1:3][m]).sum(-1).clamp(-1, 1)))
                    acc.append((o[..., 3][m].mean().item() * tr.scale, ang.median().item()))
                if(s % EVERY == 0):
                    a = np.mean(acc[-EVERY:], axis=0)
                    out.append(f"{a[0]:.2f} m/{a[1]:.0f} deg")
            print(f"{'moved hits' if moved else 'real hits '} seed {seed} | distance / direction error every {EVERY} steps: " + "  ".join(out), flush=True)


if(__name__ == "__main__"):
    main()
