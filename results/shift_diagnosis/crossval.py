import sys
import time
import tomllib
import numpy as np
import torch

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import arch_test as at
from arch_test import ROOT, DEV, BATCH, Data, WideNet
sys.path[:0] = [str(ROOT / "results/hammer_speed"), str(ROOT / "results/floor_tests")]
from speed_fit import aic_onset, PAIRS
from floor_tests import calibrate, localize
from localization.cnn_attention import SELDNet
from training.train import loss_fn

# 5-fold cross validation over the 77 positions of the hammer (training + validation + test merged), folds by position:
# every position is tested once by a model that never saw it. Fixed number of epochs, last epoch, no selection.
#   wide    : log envelope + wide first kernel, windows moved to random q (speed fitted on the training folds), gain
#   current : SELDNet of the project, gain only (the best network so far)
#   delays  : AIC onsets (causal filter) + one speed fitted on the training folds, grid search, no training

FOLDS = 5
EPOCHS = {"wide": 30, "current": 60}


def merged(stride: int, offset: bool, w: dict, dc: dict) -> Data:
    """
    One Data with the recordings of the three splits.
    """
    parts = [Data(s, stride, offset, w, dc) for s in ("training", "validation", "test")]
    D = parts[0]
    for p in parts[1:]:
        D.sig += p.sig
        for k in ("rec_names", "lengths", "source_pos", "arr_center", "arrivals"):
            getattr(D.d, k).extend(getattr(p.d, k))
    D.d.make_windows()
    return D


def keep(D: Data, recs: set) -> None:
    D.d.windows = [x for x in D.d.windows if x[0] in recs]


def train(name: str, tr: Data, recs: set, t: dict, seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    g, rng = torch.Generator(DEV).manual_seed(seed), np.random.default_rng(seed)
    model = (WideNet if name == "wide" else SELDNet)(4, t["dropout"]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    for _ in range(EPOCHS[name]):
        model.train()
        tr.d.make_windows()
        keep(tr, recs)
        order = rng.permutation(len(tr.d.windows))
        for i in range(0, len(order), BATCH):
            x, y = tr.batch(order[i:i + BATCH], name == "wide", True, g)
            loss = loss_fn(model(x), y, t["bce_weight"], t["mse_weight"])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def test(model: torch.nn.Module, te: Data, destroy: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Error [m] and true position of every frame with a hit.
    """
    g, E, P = torch.Generator(DEV).manual_seed(1), [], []
    with torch.no_grad():
        for i in range(0, len(te.d.windows), BATCH):
            x, y = te.batch(np.arange(i, min(i + BATCH, len(te.d.windows))), False, False, g, destroy=destroy)
            o, m = model(x), y[..., 0] > 0.5
            u = o[..., 1:3] / (o[..., 1:3].norm(dim=-1, keepdim=True) + 1e-8) * o[..., 3:]
            true = y[..., 1:3] * y[..., 3:]
            E.append(((u - true).norm(dim=-1)[m] * te.scale).cpu().numpy())
            P.append((true[m] * te.scale + te.S.mean(0)).cpu().numpy().round(2))
    return np.concatenate(E), np.concatenate(P)


def summary(name: str, e: np.ndarray, p: np.ndarray) -> None:
    U = np.unique(p, axis=0)
    per = np.array([np.median(e[np.all(p == u, axis=1)]) for u in U])
    rng = np.random.default_rng(0)
    boot = np.percentile([np.median(rng.choice(per, len(per))) for _ in range(5000)], [2.5, 97.5])
    edge = np.any((U < 0.1) | (U > 3.9), axis=1)
    print(f"{name:<26} {len(U)} positions | all hits: median {np.median(e):.2f} m, P90 {np.percentile(e, 90):.2f}, <0.5 m "
          f"{100 * np.mean(e < 0.5):.0f} % | median of the positions {np.median(per):.2f} m (95 % {boot[0]:.2f}-{boot[1]:.2f}) | "
          f"border {np.median(per[edge]):.2f}, inside {np.median(per[~edge]):.2f} m | worst "
          + ", ".join(f"({U[k][0]:g},{U[k][1]:g}) {per[k]:.2f}" for k in np.argsort(per)[::-1][:5]), flush=True)


def main() -> None:
    tc, dc = (tomllib.load(open(ROOT / "configs" / f, "rb")) for f in ("train.toml", "default.toml"))
    w, t = tc["window"], tc["training"]
    tr, te = merged(w["window_stride"], True, w, dc), merged(w["val_stride"], False, w, dc)
    rec_pos = np.array(te.d.source_pos)
    S = te.S.cpu().numpy()
    U = np.unique(rec_pos, axis=0)
    fold_of = {tuple(U[k]): i % FOLDS for i, k in enumerate(np.random.default_rng(0).permutation(len(U)))}
    rec_fold = np.array([fold_of[tuple(p)] for p in rec_pos])
    tau, tp, tf = [], [], []
    for r, sig in enumerate(te.sig):
        for a in te.d.arrivals[r]:
            if(a - 300 >= 0 and a + 60 <= sig.shape[1]):
                o = np.array([aic_onset(c.astype(np.float64)) for c in sig[:, a - 300:a + 60]]) / 7680
                tau.append([o[j] - o[i] for i, j in PAIRS])
                tp.append(rec_pos[r])
                tf.append(rec_fold[r])
    tau, tp, tf = np.array(tau), np.array(tp), np.array(tf)
    res, t0 = {}, time.time()
    for f in range(FOLDS):
        m = calibrate(tau[tf != f], tp[tf != f], S, False, False)
        at.V = 1 / m["w"][0]
        k = tf == f
        res.setdefault("delays, one speed", []).append((np.linalg.norm(localize(tau[k], S, m) - tp[k], axis=1), tp[k]))
        res.setdefault("always centre", []).append((np.linalg.norm(tp[k] - 2, axis=1), tp[k]))
        train_recs = set(np.where(rec_fold != f)[0])
        te.d.make_windows()
        keep(te, set(np.where(rec_fold == f)[0]))
        for name in ("wide", "current"):
            model = train(name, tr, train_recs, t, seed=f)
            res.setdefault(name, []).append(test(model, te, 0))
            res.setdefault(name + ", delays destroyed", []).append(test(model, te, 40))
        print(f"fold {f}: speed {at.V:.0f} m/s, " + ", ".join(f"{n} {np.median(v[-1][0]):.2f}" for n, v in res.items())
              + f" | {time.time() - t0:.0f} s", flush=True)
    for n, v in res.items():
        summary(n, np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v]))
    np.savez(Path(__file__).parent / "crossval.npz", **{f"{n}|{q}": np.concatenate([x[i] for x in v])
                                                         for n, v in res.items() for i, q in enumerate(("err", "pos"))})


if(__name__ == "__main__"):
    main()
