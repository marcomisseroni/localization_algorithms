import json
import numpy as np
import torch

from pathlib import Path
from scipy import signal
from scipy.io import wavfile

import two_branch as tb
from two_branch import BATCH, DEV, EPOCHS, FOLDS, FS, ROOT, SEEDS
from band_energy import EDGES
from localization.cnn_attention import Attention, ConvBlock
from speed_fit import aic_onset

# Second branch of the two-branch network: band energies at every instant with a small CNN, against one energy per band with
# the MLP of two_branch.py. Same frozen CNN hammer_x100, hits, folds, seeds and epochs.
# Energies in time: 4 nodes x 8 bands x 20 instants of 3 ms, from 5 ms before the first onset to 55 ms after; log, minus one
# value per band (mean over nodes and instants), so the strength of the hit cancels and node ratios and time evolution stay.
# Small CNN with the blocks of SELDNet: 2 ConvBlock (32 channels, pooling 2) + 1 Attention (4 heads), mean over the time.

PRE, STEP, N_T = 38, 23, 20     # [samples], [samples], instants


def energies_in_time() -> tuple[np.ndarray, np.ndarray]:
    """
    (hits, 32, N_T) log energies and (hits, 2) positions, same hits and order of two_branch.collect.
    """
    sos_b = [signal.butter(4, (a, b), "bandpass", fs=FS, output="sos") for a, b in zip(EDGES[:-1], EDGES[1:])]
    sos_d = signal.butter(4, (850, 2400), "bandpass", fs=FS, output="sos")
    E, P = [], []
    for split in ("training", "validation", "test"):
        d = ROOT / "data" / split / "hammer"
        for rec in json.load(open(d / "dataset.json"))["recordings"]:
            x = wavfile.read(d / rec["file"])[1].T.astype(np.float64)
            x -= x.mean(axis=1, keepdims=True)
            yb = np.stack([signal.sosfilt(s, x, axis=1) for s in sos_b])        # (8, 4, N)
            yd = signal.sosfilt(sos_d, x, axis=1)
            for a in rec["arrivals"]:
                if(a - 300 < 0 or a + 600 > x.shape[1]):
                    continue
                on = a - 300 + int(min(aic_onset(c) for c in yd[:, a - 300:a + 60]))
                w = yb[:, :, on - PRE:on - PRE + STEP * N_T]                    # (8, 4, STEP * N_T)
                e = np.log10((w ** 2).reshape(8, 4, N_T, STEP).mean(axis=3) + 1e-20)
                E.append((e - e.mean(axis=(1, 2), keepdims=True)).reshape(32, N_T))
                P.append(rec["source_pos"][:2])
    return np.array(E), np.array(P)


class EnergyCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Sequential(*[ConvBlock(32, 32, 2, 1, 3, 1, 0.2) for _ in range(2)])
        self.att = Attention(32, 4, 0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 32 * N_T)
        h = self.conv(x.reshape(len(x), 32, N_T))                               # (B, 32, 5)
        return self.att(h.transpose(1, 2)).mean(dim=1)                          # (B, 32)


class Net(torch.nn.Module):
    """
    n_cnn features of the frozen CNN (0 = none) + energy branch -> (x, y), final layers as in two_branch.Head.
    """
    def __init__(self, n_cnn: int, kind: str):
        super().__init__()
        self.n_cnn = n_cnn
        self.energy = EnergyCNN() if kind == "cnn" else torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.ReLU())
        self.out = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(n_cnn + 32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.cat([x[:, :self.n_cnn], self.energy(x[:, self.n_cnn:])], dim=1))


def train_predict(X: np.ndarray, Y: np.ndarray, Xt: np.ndarray, n_cnn: int, kind: str) -> np.ndarray:
    m, s = X.mean(axis=0), X.std(axis=0) + 1e-6
    A, B, C = (torch.tensor(v, dtype=torch.float32, device=DEV) for v in ((X - m) / s, (Y - 2) / 2, (Xt - m) / s))
    out = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        net = Net(n_cnn, kind).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        for _ in range(EPOCHS):
            for idx in torch.randperm(len(A), device=DEV).split(BATCH):
                opt.zero_grad()
                torch.linalg.norm(net(A[idx] + 0.1 * torch.randn_like(A[idx])) - B[idx], dim=1).mean().backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            out.append(net(C).cpu().numpy() * 2 + 2)
    return np.stack(out)


def main() -> None:
    D = tb.collect()
    E, PE = energies_in_time()
    assert np.allclose(PE[D["hit"]], D["pos"])
    T = E[D["hit"]].reshape(len(D["pos"]), -1)                                  # (n, 32 * N_T)
    pos, split, new = D["pos"], D["split"], D["split"] != "training"
    print("parameters of the energy branch: MLP", sum(p.numel() for p in Net(128, "mlp").energy.parameters()),
          "| CNN", sum(p.numel() for p in EnergyCNN().parameters()))
    sets = {"CNN + MLP on one energy per band": (np.hstack([D["feat"], D["energy"]]), 128, "mlp"),
            "CNN + CNN on the energies in time": (np.hstack([D["feat"], T]), 128, "cnn"),
            "MLP on one energy per band, alone": (D["energy"], 0, "mlp"), "CNN on the energies in time, alone": (T, 0, "cnn")}
    P = np.unique(pos, axis=0)
    ix = [np.all(pos == p, axis=1) for p in P]
    fold_of = np.random.default_rng(0).permutation(len(P)) % FOLDS
    fold = np.array([fold_of[np.all(P == p, axis=1).argmax()] for p in pos])
    cv, ho = {}, {}
    for n, (X, k, kind) in sets.items():
        ho[n] = train_predict(X[~new], pos[~new], X[new], k, kind)
        cv[n] = np.zeros((SEEDS, len(pos), 2))
        for f in range(FOLDS):
            cv[n][:, fold == f] = train_predict(X[fold != f], pos[fold != f], X[fold == f], k, kind)
    for title, sel in (("validation (6 positions)", split[new] == "validation"), ("test (12 positions)", split[new] == "test")):
        print(title)
        tb.report("CNN hammer_x100 as it is", D["cnn"][new][sel][None], pos[new][sel])
        for n in sets:
            tb.report(n, ho[n][:, sel], pos[new][sel])
    print("5-fold CV over the 77 positions (frozen CNN not refitted)")
    tb.report("CNN hammer_x100 as it is", D["cnn"][None], pos)
    for n in sets:
        tb.report(n, cv[n], pos)
    pp = {n: np.array([np.median(np.linalg.norm(v - pos[None], axis=2)[:, k]) for k in ix]) for n, v in cv.items()}
    pp["CNN as it is"] = np.array([np.median(np.linalg.norm(D["cnn"] - pos, axis=1)[k]) for k in ix])
    names = list(sets)
    for a, b in ((names[1], names[0]), (names[1], "CNN as it is"), (names[3], names[2])):
        d, r = pp[a] - pp[b], np.random.default_rng(0)
        bt = [np.mean(r.choice(d, len(d))) for _ in range(5000)]
        print(f"CV, {a} vs {b}: better in {np.sum(d < 0)} of {len(d)}, mean difference {100 * d.mean():+.1f} cm "
              f"(95 % {100 * np.percentile(bt, 2.5):+.1f} .. {100 * np.percentile(bt, 97.5):+.1f})")


if(__name__ == "__main__"):
    main()
