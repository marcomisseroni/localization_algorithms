import argparse
import csv
import numpy as np
import tomllib
import json

from pathlib import Path
from core.data import Sample
from localization.base import Localizer
from localization.beamforming_gcc_ls import BeamformingGccLs 
from localization.wavelet_tdoa import WaveletTdoaMult
from localization.cnn_attention import CNNAttention
from detection.base import Detector
from detection.amp_thr import AmpThr
from detection.raw import Raw
from analysis.plot_results import plot_all
from core.metrics import error_stats

LOCALIZERS = {
    "bf_gcc_ls": BeamformingGccLs,
    "wv_tdoa_mlt": WaveletTdoaMult,
    "cnn_attention": CNNAttention,
}

DETECTORS= {
    "amp_thr": AmpThr,
    "raw": Raw,
}

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test the implemented algorithms to localize a source having N sensors")
    parser.add_argument('dataset_path')
    parser.add_argument("--loc", choices=LOCALIZERS.keys(), default="cnn_attention")
    parser.add_argument("--det", choices=DETECTORS.keys(), default="raw")
    parser.add_argument("--out", default=None, help="CSV of the results (default: results/<dataset>_<loc>.csv)")
    parser.add_argument("--config", default=Path(__file__).parent.parent / "configs" / "default.toml",
                        help="parameters of the algorithms (default: configs/default.toml)")
    parser.add_argument("--checkpoint", default=None,
                        help="cnn_attention: name of the checkpoint (<name>.pt in weights_dir, without .pt) chosen among "
                             "those with the same sensors and band (default: the name of the dataset folder)")
    return parser.parse_args()

def load_config(path: Path) -> dict:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return data

def run_sample(sample: Sample, loc: Localizer, det: Detector, hop: int) -> np.ndarray:
    est_pos = []
    block = sample.read(hop)
    while(block is not None):
        blocks_list = det.detect(block)
        while(blocks_list):
                curr_est = loc.load_block_from_det(blocks_list[0])
                blocks_list.pop(0)
                if(curr_est is not None):
                    est_pos.extend(np.atleast_2d(curr_est))     # (2,) or (K, 2) -> K rows of (x, y)
        block = sample.read(hop)
    return np.array(est_pos)

def compute_error(est_pos: np.ndarray, sample: Sample) -> np.ndarray | None:
    if(est_pos.shape[0] == 0):
        return None
    true_pos = sample.source_pos[:2]
    return np.linalg.norm(est_pos - true_pos, axis=1)

def print_report(err: np.ndarray) -> None:
    if(err.size == 0):
        print("No estimates produced")
        return
    s = error_stats(err)

    print("=" * 40)
    print(" Localization error report")
    print("=" * 40)
    print(f" {'Estimates':<20}{s['n']:>12d}")
    print("-" * 40)
    for label, key in (("Mean", "mean"), ("Median", "median"), ("RMSE", "rmse"),
                       ("Std", "std"), ("Min", "min"), ("Max", "max")):
        print(f" {label:<20}{s[key]:>10.3f} m")
    print("-" * 40)
    for p in (25, 75, 90, 95):
        print(f" {f'P{p}':<20}{s[f'p{p}']:>10.3f} m")
    print("-" * 40)
    for cm in (5, 10, 25, 50):
        print(f" {f'Error < {cm} cm':<20}{s[f'below_{cm}cm']:>10.1f} %")
    print("=" * 40)

def main() -> None:
    args = parse_arguments()
    dataset_path = Path(args.dataset_path)

    LocClass = LOCALIZERS[args.loc]
    DetClass = DETECTORS[args.det]

    conf = load_config(Path(args.config))
    hop = conf["stream"]["hop"]

    with open(dataset_path / "dataset.json") as f:
        data = json.load(f)

    # The network is chosen by sensor positions and band; with more than one match (e.g. speed profile and speed
    # distribution) the checkpoint named as the dataset folder (<configuration>.pt) is used, or the one of --checkpoint
    checkpoint_name = args.checkpoint if args.checkpoint is not None else dataset_path.name
    loc_kwargs = {"checkpoint_name": checkpoint_name} if args.loc == "cnn_attention" else {}

    rows = []           # one row per estimate, or one empty row if the sample has none
    all_err = []
    n_missed = 0
    n_samples = len(data["recordings"])

    for i in range(n_samples):
        sample = Sample(dataset_path / "dataset.json", i, filter_order=conf["band"]["filter_order"], 
                        low_cutoff=conf["band"]["low_cutoff"], high_cutoff=conf["band"]["high_cutoff"])
        name = Path(data["recordings"][i]["file"]).stem
        true_x, true_y = sample.source_pos[:2]
        # Distance between the source and the centre of the sensor array (mean of the sensor positions)
        dist = np.linalg.norm(sample.source_pos[:2] - sample.sensors_pos[:, :2].mean(axis=0))

        # New objects for every sample, so that no state is carried over
        loc = LocClass(
            sensor_pos=sample.sensors_pos,
            fs=sample.fs,
            c=sample.c,
            room_dim=sample.room_dim,
            pre_margin=conf["event"]["pre_margin"],
            low_cutoff = conf["band"]["low_cutoff"],
            high_cutoff = conf["band"]["high_cutoff"],
            **conf["localization"][args.loc],
            **loc_kwargs
        )
        det = DetClass(
            fs=sample.fs,
            N=sample.N,
            pre_margin=conf["event"]["pre_margin"],
            **conf["detection"][args.det]
        )

        est_pos = run_sample(sample, loc, det, hop)
        err = compute_error(est_pos, sample)
        if(err is None):
            n_missed += 1
            rows.append([name, true_x, true_y, "", "", ""])
            print(f"[{i + 1}/{n_samples}] {name} (distance {dist:.2f} m): no estimate")
            continue
        for p, e in zip(est_pos, err):
            rows.append([name, true_x, true_y, p[0], p[1], e])
        all_err.extend(err)
        print(f"[{i + 1}/{n_samples}] {name} (distance {dist:.2f} m): {len(err)} estimates, median error {np.median(err):.3f} m")

    out_path = Path(args.out) if args.out is not None else Path("results") / f"{dataset_path.name}_{args.loc}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", "true_x", "true_y", "est_x", "est_y", "error_m"])
        writer.writerows(rows)
    print(f"Results written to {out_path}")

    print(f"Samples with at least one estimate: {n_samples - n_missed}/{n_samples}")
    print_report(np.array(all_err))

    plot_all(out_path, dataset_path, out_path.parent)

if(__name__ == "__main__"):
    main()