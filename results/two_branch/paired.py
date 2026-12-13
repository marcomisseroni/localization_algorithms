import numpy as np

from pathlib import Path
from two_branch import train_predict, FOLDS

# Paired comparison per position, two branches vs CNN as it is and vs the same head without energies (features.npz)
D = np.load(Path(__file__).parent / "features.npz")
pos, split = D["pos"], D["split"]
P = np.unique(pos, axis=0)
ix = [np.all(pos == p, axis=1) for p in P]
held = np.array([split[k][0] != "training" for k in ix])
fold_of = np.random.default_rng(0).permutation(len(P)) % FOLDS
fold = np.array([fold_of[np.all(P == p, axis=1).argmax()] for p in pos])
two = np.hstack([D["feat"], D["energy"]])
new = split != "training"


def per_position(est: np.ndarray, sel: np.ndarray) -> np.ndarray:
    e = np.linalg.norm(est - pos[sel][None], axis=2)
    return np.array([np.median(e[:, k[sel]]) if k[sel].any() else np.nan for k in ix])


def compare(name: str, a: np.ndarray, b: np.ndarray) -> None:
    d = a - b
    d = d[np.isfinite(d)]
    r = np.random.default_rng(0)
    bt = [np.mean(r.choice(d, len(d))) for _ in range(5000)]
    print(f"{name:<62} {len(d)} positions | better in {np.sum(d < 0)} | mean difference {100 * d.mean():+.0f} cm "
          f"(95 % {100 * np.percentile(bt, 2.5):+.0f} .. {100 * np.percentile(bt, 97.5):+.0f})")


def cv(X: np.ndarray) -> np.ndarray:
    out = np.zeros((3, len(pos), 2))
    for f in range(FOLDS):
        out[:, fold == f] = train_predict(X[fold != f], pos[fold != f], X[fold == f], 128)
    return out


everything = np.ones(len(pos), bool)
cnn = per_position(D["cnn"][None], everything)
h_two, h_one = (per_position(train_predict(X[~new], pos[~new], X[new], 128), new) for X in (two, D["feat"]))
c_two, c_one = per_position(cv(two), everything), per_position(cv(D["feat"]), everything)
compare("val + test, never seen by any part: two branches vs CNN", h_two, np.where(held, cnn, np.nan))
compare("val + test: two branches vs head without energies", h_two, h_one)
compare("CV: two branches vs CNN", c_two, cnn)
compare("CV: two branches vs head without energies", c_two, c_one)
