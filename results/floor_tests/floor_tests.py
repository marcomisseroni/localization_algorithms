import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from scipy import signal
from scipy.io import wavfile

ROOT = Path("/home/m4rch0/marco/master/master_thesis/localization_algorithms")
sys.path.insert(0, str(ROOT / "results/hammer_speed"))
from speed_fit import aic_onset, fit, PAIRS

# Floor tests on the hammer hits (no training): where the one-speed model fails (map), direction dependence of the
# speed (anisotropy), speed vs distance and vs frequency (dispersion), amplitude vs distance per sensor.

OUT = ROOT / "results/floor_tests"
FS = 7680
PRE, POST = 300, 60
BAND = (850.0, 2400.0)
SUB_BANDS = [(850.0, 1200.0), (1200.0, 1700.0), (1700.0, 2400.0), (2400.0, 3400.0)]
AMP_BANDS = [(350.0, 650.0), (850.0, 2400.0)]
SAT = 3.6                                     # |x| above this = clipped channel (full scale ~3.9)
NEAR_M = 1.5
NODES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0])   # travel-time curve t(d), piecewise linear
GRID = np.arange(0.0, 4.0001, 0.02)


def split_positions() -> dict:
    out = {}
    for s in ("training", "validation", "test"):
        for r in json.load(open(ROOT / "data" / s / "hammer" / "dataset.json"))["recordings"]:
            out[tuple(r["source_pos"][:2])] = s
    return out


def env_delay(e: np.ndarray, i: int, j: int, max_lag: int = 60) -> float:
    """
    Delay t_j - t_i [samples] from the peak of the cross-correlation of two envelopes, parabolic interpolation.
    """
    a, b = e[i] - e[i].mean(), e[j] - e[j].mean()
    cc = signal.correlate(b, a, mode="full")
    lags = signal.correlation_lags(len(b), len(a), mode="full")
    m = np.abs(lags) <= max_lag
    cc, lags = cc[m], lags[m]
    k = int(np.argmax(cc))
    if(0 < k < len(cc) - 1):
        y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
        return lags[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float(lags[k])


def collect() -> dict:
    """
    One pass over all the hits: onset delays in BAND, onset and envelope delays per sub band, amplitudes.
    """
    sos = signal.butter(4, BAND, "bandpass", fs=FS, output="sos")
    sos_sub = [signal.butter(4, b, "bandpass", fs=FS, output="sos") for b in SUB_BANDS]
    sos_amp = [signal.butter(4, b, "bandpass", fs=FS, output="sos") for b in AMP_BANDS]
    D = {k: [] for k in ("tau", "pos", "dist", "tau_sub", "tau_env", "amp", "sat")}
    for split in ("training", "validation", "test"):
        d = ROOT / "data" / split / "hammer"
        data = json.load(open(d / "dataset.json"))
        S = np.array(data["sensor_pos"])[:, :2]
        for rec in data["recordings"]:
            _, x = wavfile.read(d / rec["file"])
            x = x.T.astype(np.float64)                                           # (4, N)
            y = signal.sosfiltfilt(sos, x, axis=1)
            ys = [signal.sosfiltfilt(s, x, axis=1) for s in sos_sub]
            ya = [signal.sosfiltfilt(s, x, axis=1) for s in sos_amp]
            p = np.array(rec["source_pos"][:2])
            r = np.linalg.norm(S - p, axis=1)                                    # (4,)
            for a in rec["arrivals"]:
                if(a - PRE < 0 or a + POST > y.shape[1]):
                    continue
                w = slice(a - PRE, a + POST)
                t = np.array([aic_onset(y[ch, w]) for ch in range(4)]) / FS
                D["tau"].append([t[j] - t[i] for i, j in PAIRS])
                ts, te = [], []
                for yb in ys:
                    tb = np.array([aic_onset(yb[ch, w]) for ch in range(4)]) / FS
                    ts.append([tb[j] - tb[i] for i, j in PAIRS])
                    e = np.abs(signal.hilbert(yb[:, a - PRE:a + 2 * POST], axis=1))     # (4, L)
                    te.append([env_delay(e, i, j) / FS for i, j in PAIRS])
                D["tau_sub"].append(ts)
                D["tau_env"].append(te)
                D["amp"].append([np.abs(yb[:, a - 60:a + 120]).max(axis=1) for yb in ya])
                D["sat"].append(np.abs(x[:, a - 300:a + 300]).max(axis=1) > SAT)
                D["pos"].append(p)
                D["dist"].append(r)
    D = {k: np.array(v) for k, v in D.items()}
    D["S"] = S
    return D


# ---------------------------------------------------------------- travel-time model: t = f(d_eff), anisotropic
def eff_dist(P: np.ndarray, S: np.ndarray, ratio: float, theta: float) -> np.ndarray:
    """
    Elliptical distance (det 1): slow axis at angle theta is stretched by sqrt(ratio), fast axis shrunk. (n, 4)
    """
    u = P[:, None, :] - S[None]                                                   # (n, 4, 2)
    c, s = np.cos(theta), np.sin(theta)
    a = u[..., 0] * c + u[..., 1] * s
    b = -u[..., 0] * s + u[..., 1] * c
    return np.sqrt(a ** 2 / ratio + b ** 2 * ratio)


def hat_basis(d: np.ndarray) -> np.ndarray:
    """
    Piecewise-linear basis on NODES, first node dropped (constant cancels in delays). (..., K-1)
    """
    B = np.stack([np.interp(d, NODES, np.eye(len(NODES))[k]) for k in range(1, len(NODES))], axis=-1)
    return B


def fit_model(tau: np.ndarray, P: np.ndarray, S: np.ndarray, ratio: float, theta: float,
              curve: bool) -> tuple[np.ndarray, float]:
    """
    Least squares of the delays: curve=False -> t = d_eff / c (one parameter), True -> t = f(d_eff) piecewise.
    Returns parameters and residual RMS [s].
    """
    de = eff_dist(P, S, ratio, theta)                                              # (n, 4)
    F = hat_basis(de) if curve else de[..., None]                                 # (n, 4, K)
    A = np.stack([F[:, j] - F[:, i] for i, j in PAIRS], axis=1).reshape(-1, F.shape[-1])
    w = np.linalg.lstsq(A, tau.ravel(), rcond=None)[0]
    return w, float(np.sqrt(np.mean((tau.ravel() - A @ w) ** 2)))


def predict(P: np.ndarray, S: np.ndarray, model: dict) -> np.ndarray:
    de = eff_dist(P, S, model["ratio"], model["theta"])
    t = hat_basis(de) @ model["w"] if model["curve"] else de * model["w"][0]   # (n, 4)
    return np.stack([t[:, j] - t[:, i] for i, j in PAIRS], axis=1)


def calibrate(tau: np.ndarray, P: np.ndarray, S: np.ndarray, aniso: bool, curve: bool) -> dict:
    best = None
    ratios = np.linspace(0.5, 2.0, 31) if aniso else [1.0]
    thetas = np.deg2rad(np.arange(0, 180, 7.5)) if aniso else [0.0]
    for r in ratios:
        for th in thetas:
            w, rms = fit_model(tau, P, S, r, th, curve)
            if(best is None or rms < best["rms"]):
                best = dict(ratio=r, theta=th, w=w, rms=rms, curve=curve)
    return best


def localize(tau: np.ndarray, S: np.ndarray, model: dict) -> np.ndarray:
    gx, gy = np.meshgrid(GRID, GRID, indexing="ij")
    G = np.stack([gx.ravel(), gy.ravel()], axis=1)
    pred = predict(G, S, model)                                                    # (G, 6)
    return G[np.argmin(((pred[None] - tau[:, None]) ** 2).sum(axis=2), axis=1)]


def variogram(res: np.ndarray, pos: np.ndarray) -> tuple[list, float]:
    P = sorted({tuple(p) for p in pos})
    R = np.array([res[np.all(pos == p, axis=1)].mean(axis=0) for p in P]) * 1e3
    Pa = np.array(P)
    dpos = np.linalg.norm(Pa[:, None] - Pa[None], axis=2)
    diff = np.linalg.norm(R[:, None] - R[None], axis=2) / np.sqrt(R.shape[1])
    iu = np.triu_indices(len(P), 1)
    out = []
    for lo, hi in ((0.4, 0.6), (0.9, 1.2), (1.9, 2.1), (2.9, 6)):
        m = (dpos[iu] > lo) & (dpos[iu] < hi)
        out.append(np.median(diff[iu][m]))
    return out, float(np.sqrt(np.mean(R ** 2)))


def per_sensor_residual(res: np.ndarray) -> np.ndarray:
    """
    Pair residuals (n, 6) -> residual of each sensor's arrival time (n, 4), zero mean over the sensors.
    """
    A = np.zeros((6, 4))
    for q, (i, j) in enumerate(PAIRS):
        A[q, i], A[q, j] = -1, 1
    A = np.vstack([A, np.ones(4)])
    rhs = np.hstack([res, np.zeros((len(res), 1))]).T
    return np.linalg.lstsq(A, rhs, rcond=None)[0].T


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    D = collect()
    tau, pos, dist, S = D["tau"], D["pos"], D["dist"], D["S"]
    sp = split_positions()
    split = np.array([sp[tuple(p)] for p in pos])
    tr = split == "training"
    far = dist.min(axis=1) > NEAR_M
    rep = []
    for p in {tuple(q) for q in pos}:
        rep.append(np.std(tau[np.all(pos == p, axis=1)], axis=0))
    rep_ms = 1e3 * np.median(rep)
    print(f"{len(tau)} hits, repeatability of the delays at the same position: median std {rep_ms:.3f} ms")

    # ------------------------------------------------ 1. map of the one-speed residual, per sensor
    dd_all = np.stack([dist[:, j] - dist[:, i] for i, j in PAIRS], axis=1)       # (n, 6) path differences
    c, _, res = fit(tau, dd_all, False)
    e = per_sensor_residual(res) * 1e3                                             # (n, 4) [ms]
    P = np.array(sorted({tuple(p) for p in pos}))
    E = np.array([e[np.all(pos == p, axis=1)].mean(axis=0) for p in P])          # (n_pos, 4)
    rms_pos = np.sqrt(np.mean(E ** 2, axis=1))
    wall = np.minimum.reduce([P[:, 0], 4 - P[:, 0], P[:, 1], 4 - P[:, 1]])
    dmin = np.linalg.norm(P[:, None] - S[None], axis=2).min(axis=1)
    print(f"\n[1] one speed {c:.0f} m/s; per-position RMS of the sensor residuals: median {np.median(rms_pos):.2f} ms,"
          f" max {rms_pos.max():.2f} ms")
    print(f"    corr(residual RMS, distance to nearest sensor) = {np.corrcoef(rms_pos, dmin)[0, 1]:+.2f}, "
          f"corr(residual RMS, distance to wall) = {np.corrcoef(rms_pos, wall)[0, 1]:+.2f}")
    worst = np.argsort(rms_pos)[::-1][:6]
    print("    worst positions: " + ", ".join(f"({P[k, 0]:.1f},{P[k, 1]:.1f}) {rms_pos[k]:.2f}" for k in worst))
    # residual of each sensor vs its own distance (speed vs distance shows as a trend)
    for k in range(4):
        dk = np.linalg.norm(P - S[k], axis=1)
        print(f"    S{k + 1}: corr(residual of S{k + 1}, distance to S{k + 1}) = {np.corrcoef(E[:, k], dk)[0, 1]:+.2f}")
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.6))
    lim = np.percentile(np.abs(E), 98)
    for k in range(4):
        ax = axs[k]
        sc = ax.scatter(P[:, 0], P[:, 1], c=E[:, k], cmap="RdBu_r", vmin=-lim, vmax=lim, s=120, edgecolor="k", lw=0.3)
        ax.plot(*S[k], marker="*", color="gold", ms=18, mec="k")
        ax.set_title(f"Arrival-time residual at S{k + 1} [ms]\n(red = later than one-speed model)", fontsize=10)
        fig.colorbar(sc, ax=ax, fraction=0.046)
    sc = axs[4].scatter(P[:, 0], P[:, 1], c=rms_pos, cmap="viridis", s=120, edgecolor="k", lw=0.3)
    axs[4].set_title("RMS residual over the 4 sensors [ms]", fontsize=10)
    fig.colorbar(sc, ax=axs[4], fraction=0.046)
    for ax in axs:
        ax.plot(S[:, 0], S[:, 1], "k^", ms=8)
        ax.set_xlim(-0.3, 4.3)
        ax.set_ylim(-0.3, 4.3)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    fig.suptitle(f"Hammer hits, onset delays 850-2400 Hz, one-speed model c = {c:.0f} m/s (sensors = triangles)")
    fig.tight_layout()
    fig.savefig(OUT / "residual_map.png", dpi=200)

    # residual vs own distance, all sensors pooled
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    dk = np.linalg.norm(P[:, None] - S[None], axis=2)
    ax.scatter(dk.ravel(), E.ravel(), s=14, alpha=0.6)
    bins = np.arange(0, 6.01, 0.5)
    idx = np.digitize(dk.ravel(), bins)
    mb = [(bins[i - 1] + 0.25, np.median(E.ravel()[idx == i])) for i in range(1, len(bins)) if (idx == i).sum() > 3]
    ax.plot(*np.array(mb).T, "r-o", label="median per 0.5 m")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Source - sensor distance [m]")
    ax.set_ylabel("Arrival-time residual [ms]")
    ax.set_title(f"Residual of the one-speed model ({c:.0f} m/s) vs distance")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "residual_vs_distance.png", dpi=200)

    # ------------------------------------------------ 2.+3a. models calibrated on training, localization val / test
    print("\n[2/3a] travel-time models calibrated on TRAINING hits only; localization of validation / test hits")
    rows = []
    for name, aniso, curve, sel in (("one speed (all hits)", False, False, tr),
                                    ("one speed (far hits)", False, False, tr & far),
                                    ("elliptic anisotropy", True, False, tr),
                                    ("elliptic anisotropy (far hits)", True, False, tr & far),
                                    ("speed vs distance t(d)", False, True, tr),
                                    ("anisotropy + t(d)", True, True, tr)):
        m = calibrate(tau[sel], pos[sel], S, aniso, curve)
        res_all = tau - predict(pos, S, m)
        vg, rmsp = variogram(res_all, pos)
        out = {}
        for s in ("validation", "test"):
            k = split == s
            err = np.linalg.norm(localize(tau[k], S, m) - pos[k], axis=1)
            out[s] = (np.median(err), np.percentile(err, 90), 100 * np.mean(err < 0.5))
        extra = f"ratio {m['ratio']:.2f}, slow axis {np.rad2deg(m['theta']):.0f} deg" if aniso else ""
        if(not curve):
            extra += f", c {1 / m['w'][0]:.0f} m/s"
        rows.append((name, m, vg, rmsp, out))
        print(f"  {name:<32} train-fit RMS {1e3 * m['rms']:.3f} ms {extra}")
        print(f"     val median {out['validation'][0]:.2f} P90 {out['validation'][1]:.2f} | test median "
              f"{out['test'][0]:.2f} P90 {out['test'][1]:.2f} <0.5 m {out['test'][2]:.0f} % | per-position residual "
              f"RMS {rmsp:.3f} ms, neighbours 0.5/1/2/3-6 m: " + " / ".join(f"{v:.2f}" for v in vg))
        if(curve):
            dd = np.linspace(0.5, 5.5, 11)
            tt = hat_basis(dd) @ m["w"]
            print("     apparent speed (slope) per segment: " + ", ".join(
                f"{a:.1f}-{b:.1f} m {(b - a) / (tb - ta):.0f}" for a, b, ta, tb in zip(dd[:-1], dd[1:], tt[:-1], tt[1:])))

    # direction: speed per pair on far hits
    print("\n  speed per pair, hits far from every sensor (pairs along x: S1-S2, S3-S4; along y: S1-S4, S2-S3):")
    print("   " + ", ".join(f"S{i + 1}-S{j + 1} {1 / np.linalg.lstsq(dd_all[far, q:q + 1], tau[far, q], rcond=None)[0][0]:.0f}"
                          for q, (i, j) in enumerate(PAIRS)))

    # ------------------------------------------------ 3b. dispersion: speed per frequency band (far hits)
    print("\n[3b] speed per frequency band, hits far from every sensor (> 1.5 m)")
    fc, cs_on, cs_env = [], [], []
    for b, band in enumerate(SUB_BANDS):
        c_on, _, r_on = fit(D["tau_sub"][far, b], dd_all[far], False)
        c_env, _, r_env = fit(D["tau_env"][far, b], dd_all[far], False)
        fc.append(np.sqrt(band[0] * band[1]))
        cs_on.append(c_on)
        cs_env.append(c_env)
        print(f"   {band[0]:.0f}-{band[1]:.0f} Hz: onset {c_on:.0f} m/s (RMS {1e3 * np.sqrt(np.mean(r_on ** 2)):.2f} ms), "
              f"envelope peak {c_env:.0f} m/s (RMS {1e3 * np.sqrt(np.mean(r_env ** 2)):.2f} ms)")
    fc = np.array(fc)
    sl = np.polyfit(np.log(fc), np.log(cs_env), 1)[0]
    print(f"   envelope speed ~ f^{sl:.2f} (thin plate bending waves: f^0.5)")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(fc, cs_on, "o-", label="onset (AIC)")
    ax.plot(fc, cs_env, "s-", label="envelope peak (group)")
    ref = cs_env[0] * np.sqrt(fc / fc[0])
    ax.plot(fc, ref, "k--", lw=1, label=r"$\propto\sqrt{f}$ (bending waves)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(fc)
    ax.set_xticklabels([f"{a:.0f}-{b:.0f}" for a, b in SUB_BANDS], fontsize=8)
    ax.set_xlabel("Band [Hz]")
    ax.set_ylabel("Fitted speed [m/s]")
    ax.set_title("Speed vs frequency, hammer hits far from all sensors")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "speed_vs_band.png", dpi=200)

    # ------------------------------------------------ 4. amplitude vs distance, per sensor
    print("\n[4] amplitude vs distance (clipped channels excluded): A_dB = source + gain_k - 20 n log10 d - 8.69 a d")
    for b, band in enumerate(AMP_BANDS):
        A = 20 * np.log10(D["amp"][:, b])                                          # (n, 4)
        ok = ~D["sat"] & (dist > 0.3)
        rows_A, rhs = [], []
        for h in range(len(A)):
            ks = np.where(ok[h])[0]
            if(len(ks) < 3):
                continue
            for k in ks:
                g = np.zeros(4)
                g[k] = 1
                g -= ok[h].astype(float) / len(ks)                                 # remove the per-hit source term
                rows_A.append(np.concatenate([g, [-20 * (np.log10(dist[h, k]) - np.mean(np.log10(dist[h, ks]))),
                                                  -8.686 * (dist[h, k] - np.mean(dist[h, ks]))]]))
                rhs.append(A[h, k] - np.mean(A[h, ks]))
        M = np.vstack([np.array(rows_A), [1, 1, 1, 1, 0, 0]])
        y = np.concatenate([rhs, [0]])
        sol = np.linalg.lstsq(M, y, rcond=None)[0]
        r = y[:-1] - M[:-1] @ sol
        print(f"   {band[0]:.0f}-{band[1]:.0f} Hz: gains per sensor {np.round(sol[:4], 1)} dB, spreading n = {sol[4]:.2f}, "
              f"attenuation a = {sol[5]:.3f} /m, residual RMS {np.sqrt(np.mean(r ** 2)):.1f} dB")
    print(f"   clipped channels: {D['sat'].sum()} of {D['sat'].size}; "
          f"{100 * D['sat'][dist < 0.75].mean():.0f} % of the channels with the source < 0.75 m")


if(__name__ == "__main__"):
    main()
