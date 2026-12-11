import csv
import json
import sys
import tomllib
import numpy as np

from pathlib import Path

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
sys.path.insert(0, str(ROOT))
from core.data import Sample
from localization.beamforming_gcc_ls import BeamformingGccLs
from localization.wavelet_tdoa import WaveletTdoaMult

TEST = ROOT / "data/test/hammer"
OUT = ROOT / "results/hammer_classic"
POST = 1000                     # samples after the hit peak in the cut (~0.13 s), PRE = event.pre_margin (720)
C_LIST = [900, 1100, 1200, 1300, 1500, 1800]
WV_RANGE = (800.0, 2000.0, 60)  # wv_tdoa_mlt searches the speed here (the floor has no single speed, ~1100-1800 m/s)


def events(data: dict, i: int, conf: dict) -> tuple[Sample, list[np.ndarray]]:
    """
    Filtered recording (causal, block by block as in evaluate.py) cut around every labelled hit (oracle detection).
    """
    band = conf["band"]
    s = Sample(TEST / "dataset.json", i, band["low_cutoff"], band["high_cutoff"], band["filter_order"], data=data)
    blocks = []
    b = s.read(conf["stream"]["hop"])
    while(b is not None):
        blocks.append(b)
        b = s.read(conf["stream"]["hop"])
    x = np.concatenate(blocks, axis=1)                                          # (N, L)
    pre = conf["event"]["pre_margin"]
    cuts = [x[:, a - pre:a + POST] for a in data["recordings"][i]["arrivals"] if a - pre >= 0 and a + POST <= x.shape[1]]
    return s, cuts


def run(name: str, make_loc, data: dict, conf: dict) -> np.ndarray:
    rows, errs = [], []
    for i, rec in enumerate(data["recordings"]):
        s, cuts = events(data, i, conf)
        for cut in cuts:
            loc = make_loc(s)
            est = loc.load_block_from_det(cut)
            if(est is None):
                rows.append([rec["file"][:-4], *s.source_pos[:2], "", "", ""])
                continue
            est = np.atleast_2d(est)[0]
            e = float(np.linalg.norm(est - s.source_pos[:2]))
            errs.append(e)
            rows.append([rec["file"][:-4], *s.source_pos[:2], est[0], est[1], e])
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", "true_x", "true_y", "est_x", "est_y", "error_m"])
        w.writerows(rows)
    errs = np.array(errs)
    n = len(rows)
    print(f"{name:<22} estimates {len(errs)}/{n}  median {np.median(errs):.2f} m  P90 {np.percentile(errs, 90):.2f} m  "
          f"<0.5 m {100 * np.mean(errs < 0.5):.0f} %", flush=True)
    return errs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    conf = tomllib.load(open(ROOT / "configs/default.toml", "rb"))
    data = json.load(open(TEST / "dataset.json"))
    common = lambda s: dict(sensor_pos=s.sensors_pos, fs=s.fs, room_dim=s.room_dim, pre_margin=conf["event"]["pre_margin"],
                            low_cutoff=conf["band"]["low_cutoff"], high_cutoff=conf["band"]["high_cutoff"])
    for c in C_LIST:
        run(f"bf_gcc_ls_c{c}", lambda s: BeamformingGccLs(c=float(c), **common(s), **conf["localization"]["bf_gcc_ls"]),
            data, conf)
    wv = dict(conf["localization"]["wv_tdoa_mlt"], v_min=WV_RANGE[0], v_max=WV_RANGE[1], v_count=WV_RANGE[2])
    run("wv_tdoa_mlt_v800-2000", lambda s: WaveletTdoaMult(c=None, **common(s), **wv), data, conf)


if(__name__ == "__main__"):
    main()
