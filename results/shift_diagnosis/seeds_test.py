import sys
import tomllib
import numpy as np
import torch

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from arch_test import ROOT, DEV, BATCH, Data, WideNet, error
from training.train import loss_fn

# wide_env with 3 seeds and wide_raw (same network on the waveform, without log envelope), 30 epochs, last epoch, no
# selection on the test. Real windows of validation and test, with the delays intact, destroyed (+-40 samples) and with
# the random gain of the training.

EPOCHS = 30


def main() -> None:
    tc, dc = (tomllib.load(open(ROOT / "configs" / f, "rb")) for f in ("train.toml", "default.toml"))
    w, t = tc["window"], tc["training"]
    va, te = Data("validation", w["val_stride"], False, w, dc), Data("test", w["val_stride"], False, w, dc)
    for name, seed in (("wide_env", 0), ("wide_env", 1), ("wide_env", 2), ("wide_raw", 0)):
        tr = Data("training", w["window_stride"], True, w, dc)
        torch.manual_seed(seed)
        g, rng = torch.Generator(DEV).manual_seed(seed), np.random.default_rng(seed)
        model = WideNet(4, t["dropout"]).to(DEV)
        if(name == "wide_raw"):
            model.env = torch.nn.Identity()
        opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        for _ in range(EPOCHS):
            model.train()
            tr.d.make_windows()
            order, last = rng.permutation(len(tr.d)), []
            for i in range(0, len(order), BATCH):
                x, y = tr.batch(order[i:i + BATCH], True, True, g)
                loss = loss_fn(model(x), y, t["bce_weight"], t["mse_weight"])
                opt.zero_grad()
                loss.backward()
                opt.step()
                last.append(loss.item())
        ge = torch.Generator(DEV).manual_seed(1)
        out = [f"{s} {error(model, d, ge, shift=False):.2f} m, destroyed {error(model, d, ge, shift=False, destroy=40):.2f} m"
               for s, d in (("val", va), ("test", te))]
        print(f"{name} seed {seed}: train loss {np.mean(last):.3f} | " + " | ".join(out), flush=True)


if(__name__ == "__main__"):
    main()
