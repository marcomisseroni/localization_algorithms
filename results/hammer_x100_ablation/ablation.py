import json
import sys
import tomllib
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results" / "hammer_ablation"))
from cnn_ablation import modify
from core.data import Sample
from detection.raw import Raw
from executables.evaluate import run_sample
from executables.generate_dataset import MEASURED_C, shift_channels
from localization.cnn_attention import CNNAttention

# Does a checkpoint use the delays? Usage: python ablation.py <checkpoint name> [...]
# Test recordings changed before the band-pass filter, then localized as in evaluate.py. Changes of cnn_ablation.py plus
#   move : the sensors are delayed as if the source were in a random q of the square (waveforms and amplitudes stay
#          those of p). A network that uses the delays answers q, one that uses waveforms or amplitudes answers p

TEST = ROOT / "data/test/hammer"
SEED = 0
DRAWS = 3
MODES = ["none", "equal_amp", "shift_10", "shift_40", "equal_amp+shift_40", "perm", "move"]


def main() -> None:
    conf = tomllib.load(open(ROOT / "configs/default.toml", "rb"))
    band = conf["band"]
    sos_band = (band["low_cutoff"], band["high_cutoff"], band["filter_order"])
    data = json.load(open(TEST / "dataset.json"))
    for name in sys.argv[1:]:
        print(f"== {name}")
        for mode in MODES:
            rng = np.random.default_rng(SEED)
            est_all, p_all, q_all = [], [], []
            for _ in range(1 if mode in ("none", "equal_amp") else DRAWS):
                for i in range(len(data["recordings"])):
                    s = Sample(TEST / "dataset.json", i, *sos_band, data=data)
                    p = np.array(s.source_pos[:2])
                    q = p
                    if(mode == "move"):
                        sensors = np.array(s.sensors_pos)[:, :2]               # (N, 2)
                        q = rng.uniform(sensors.min(axis=0), sensors.max(axis=0))
                        delay = (np.linalg.norm(sensors - q, axis=1)
                                 - np.linalg.norm(sensors - p, axis=1)) / MEASURED_C * s.fs    # (N,) [samples]
                        s.signals = shift_channels(s.signals, delay - delay.mean())
                    else:
                        s.signals = modify(s.signals, mode, rng, sos_band)
                    loc = CNNAttention(sensor_pos=s.sensors_pos, fs=s.fs, c=s.c, room_dim=s.room_dim,
                                       pre_margin=conf["event"]["pre_margin"], low_cutoff=band["low_cutoff"],
                                       high_cutoff=band["high_cutoff"], **conf["localization"]["cnn_attention"],
                                       checkpoint_name=name)
                    det = Raw(fs=s.fs, N=s.N, pre_margin=conf["event"]["pre_margin"], **conf["detection"]["raw"])
                    est = run_sample(s, loc, det, conf["stream"]["hop"])       # (E, 2)
                    est_all.extend(est)
                    p_all.extend([p] * len(est))
                    q_all.extend([q] * len(est))
            est, p, q = np.array(est_all), np.array(p_all), np.array(q_all)
            for label, ref in (("", p),) if mode != "move" else ((" vs p", p), (" vs q", q)):
                e = np.linalg.norm(est - ref, axis=1)
                print(f"{mode + label:<20} n {len(e):5d}  median {np.median(e):.2f} m  P90 {np.percentile(e, 90):.2f} m  "
                      f"<0.5 m {100 * np.mean(e < 0.5):.0f} %", flush=True)
        centre = np.linalg.norm(p - 2.0, axis=1), np.linalg.norm(q - 2.0, axis=1)
        print(f"always the centre: median vs p {np.median(centre[0]):.2f} m, vs q {np.median(centre[1]):.2f} m")


if(__name__ == "__main__"):
    main()
