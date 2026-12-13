import json
import sys
import tomllib
import numpy as np
import torch

from pathlib import Path
from scipy import signal
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "results/band_energy"), str(ROOT / "results/hammer_speed"), str(ROOT / "results/floor_tests")]
from band_energy import EDGES
from localization.cnn_attention import SELDNet, normalize_input
from speed_fit import aic_onset
from training.loader import FootstepDataset

# Two-branch network on the real hammer hits: frozen CNN (checkpoint hammer_x100, raw filtered signal -> 128 features of the
# frame of the hit) + small MLP on the band energies (32 -> 32), joined by a final layer -> (x, y). Only the new part is
# trained, on real hits. Controls: the same head without energies, the energies alone, the CNN as it is.

FS = 7680
CKPT = "hammer_x100"
OFFSETS = 4                     # windows per hit, the hit falls at a random sample in [2400, 9600)
ENERGY_WIN = (-15, 62)          # [samples] 10 ms around the first onset, as in band_energy.py
FOLDS, SEEDS, EPOCHS, BATCH = 5, 3, 60, 256
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def collect() -> dict:
    """
    For every hit and every offset: 128 CNN features and CNN position, 32 band energies, true position, split.
    """
    ck = torch.load(ROOT / f"checkpoints/{CKPT}.pt", map_location=DEV, weights_only=True)
    net = SELDNet(4, output="polar").to(DEV).eval()
    net.load_state_dict(ck["model_state"])
    conf = tomllib.load(open(ROOT / "configs/default.toml", "rb"))
    assert conf["band"] == ck["data_params"]["band"]
    L, T, scale = ck["input_size"], ck["T"], ck["dist_scale"]
    sos_b = [signal.butter(4, (a, b), "bandpass", fs=FS, output="sos") for a, b in zip(EDGES[:-1], EDGES[1:])]
    sos_d = signal.butter(4, (850, 2400), "bandpass", fs=FS, output="sos")
    rng = np.random.default_rng(0)
    out = {k: [] for k in ("feat", "cnn", "energy", "pos", "split", "hit")}
    n_hit = 0
    for split in ("training", "validation", "test"):
        d = ROOT / "data" / split / "hammer"
        ds = FootstepDataset(d, L, L, scale, T, conf)                           # only for the filtered signals
        files = {Path(r["file"]).stem: r for r in json.load(open(d / "dataset.json"))["recordings"]}
        for r, name in enumerate(ds.rec_names):
            rec = files[name]
            filt = np.load(ds.cache_dir / f"{name}_signal.npy")                 # (4, N) input of the CNN
            x = wavfile.read(d / rec["file"])[1].T.astype(np.float64)
            x -= x.mean(axis=1, keepdims=True)
            yb = np.stack([signal.sosfilt(s, x, axis=1) for s in sos_b])        # (K, 4, N)
            yd = signal.sosfilt(sos_d, x, axis=1)
            win, frame = [], []
            for a in rec["arrivals"]:
                if(a - 300 < 0 or a + 600 > x.shape[1]):
                    continue
                on = a - 300 + int(min(aic_onset(c) for c in yd[:, a - 300:a + 60]))
                e = np.log10(np.mean(yb[:, :, max(on + ENERGY_WIN[0], 0):on + ENERGY_WIN[1]] ** 2, axis=2) + 1e-20)
                e = (e - e.mean(axis=1, keepdims=True)).ravel()                 # (32,)
                for _ in range(OFFSETS):
                    start = int(np.clip(a - rng.integers(2400, 9600), 0, filt.shape[1] - L))
                    win.append(normalize_input(filt[:, start:start + L]))
                    frame.append(min((a - start) // (L // T), T - 1))
                    out["energy"].append(e)
                    out["pos"].append(rec["source_pos"][:2])
                    out["split"].append(split)
                    out["hit"].append(n_hit)
                n_hit += 1
            for i in range(0, len(win), 64):
                with torch.no_grad():
                    h = net.conv_blocks(torch.tensor(np.stack(win[i:i + 64]), dtype=torch.float32, device=DEV))
                    h = net.att_blocks(h.transpose(1, 2))                       # (b, T, 128)
                    k = torch.arange(len(h)), torch.tensor(frame[i:i + 64])
                    h = h[k]                                                    # (b, 128)
                    o = net.fc_block(h)
                    u = torch.tanh(o[:, 1:3])
                    p = u / torch.linalg.norm(u, dim=1, keepdim=True) * torch.nn.functional.softplus(o[:, 3:]) * scale + 2
                out["feat"].extend(h.cpu().numpy())
                out["cnn"].extend(p.cpu().numpy())
    return {k: np.array(v) for k, v in out.items()}


class Head(torch.nn.Module):
    """
    New part of the network: optional energy branch (32 -> 32), joined with the CNN input (n_cnn numbers) -> (x, y).
    """
    def __init__(self, n_cnn: int, n_energy: int):
        super().__init__()
        self.n_cnn = n_cnn
        self.energy = torch.nn.Sequential(torch.nn.Linear(n_energy, 32), torch.nn.ReLU()) if n_energy > 0 else None
        self.out = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(n_cnn + (32 if n_energy > 0 else 0), 64),
                                       torch.nn.ReLU(), torch.nn.Linear(64, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x[:, :self.n_cnn]
        if(self.energy is not None):
            h = torch.cat([h, self.energy(x[:, self.n_cnn:])], dim=1)
        return self.out(h)


def train_predict(X: np.ndarray, Y: np.ndarray, Xt: np.ndarray, n_cnn: int) -> np.ndarray:
    """
    Predictions (SEEDS, n, 2) in m, fixed epochs, one network per seed.
    """
    m, s = X.mean(axis=0), X.std(axis=0) + 1e-6
    A, B, C = (torch.tensor(v, dtype=torch.float32, device=DEV) for v in ((X - m) / s, (Y - 2) / 2, (Xt - m) / s))
    out = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        net = Head(n_cnn, X.shape[1] - n_cnn).to(DEV)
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


def report(name: str, est: np.ndarray, pos: np.ndarray) -> None:
    """
    est (S, n, 2): errors of the single networks (pooled over the seeds), and range of the medians of the seeds.
    """
    e = np.linalg.norm(est - pos[None], axis=2)                                 # (S, n)
    med = np.median(e, axis=1)
    P = np.unique(pos, axis=0)
    pp = np.array([np.median(e[:, np.all(pos == p, axis=1)]) for p in P])
    print(f"  {name:<38} median {np.median(e):.2f} m (seeds {med.min():.2f}-{med.max():.2f})  P90 {np.percentile(e, 90):.2f} m  "
          f"<0.5 m {100 * np.mean(e < 0.5):3.0f} %  | median of the positions {np.median(pp):.2f} m", flush=True)


def main() -> None:
    D = collect()
    np.savez(Path(__file__).parent / "features.npz", **D)
    pos, split = D["pos"], D["split"]
    sets = {"head on CNN features, no energies": (D["feat"], 128), "TWO BRANCHES: CNN features + energies": (np.hstack([D["feat"], D["energy"]]), 128),
            "head on CNN (x, y), no energies": (D["cnn"], 2), "CNN (x, y) + energies": (np.hstack([D["cnn"], D["energy"]]), 2),
            "energies alone": (D["energy"], 0)}
    P = np.unique(pos, axis=0)
    fold_of = np.random.default_rng(0).permutation(len(P)) % FOLDS              # same folds as band_energy.py
    fold = np.array([fold_of[np.all(P == p, axis=1).argmax()] for p in pos])
    print(f"{D['hit'].max() + 1} hits x {OFFSETS} windows")
    new = split != "training"
    cv = {n: np.zeros((SEEDS, len(pos), 2)) for n in sets}
    ho = {}
    for n, (X, k) in sets.items():
        ho[n] = train_predict(X[~new], pos[~new], X[new], k)
        for f in range(FOLDS):
            cv[n][:, fold == f] = train_predict(X[fold != f], pos[fold != f], X[fold == f], k)
    for title, sel in (("validation (6 positions)", split[new] == "validation"), ("test (12 positions)", split[new] == "test")):
        print(f"New part trained on the 59 training positions, {title}")
        report("CNN hammer_x100 as it is", D["cnn"][new][sel][None], pos[new][sel])
        for n in sets:
            report(n, ho[n][:, sel], pos[new][sel])
    print("5-fold CV over the 77 positions (new part only: the frozen CNN was trained with hits of 59 of them, moved elsewhere)")
    report("CNN hammer_x100 as it is", D["cnn"][None], pos)
    for n in sets:
        report(n, cv[n], pos)


if(__name__ == "__main__"):
    main()
