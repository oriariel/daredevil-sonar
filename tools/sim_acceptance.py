"""Run the Test 1-3 scenarios in simulation over several seeds and summarise the metrics.

    python tools/sim_acceptance.py --seeds 5 --out sessions/sim_acceptance [--model models/x.onnx]

The simulator validates the software chain; it is NOT a substitute for the
real tape-measure / door / dark-room tests (see README, "Limitations").
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from daredevil import evaluate as E  # noqa: E402
from daredevil.cli import _calibrate_dp, evaluate_sim, simulate_session  # noqa: E402
from daredevil.config import Config  # noqa: E402
from daredevil.dsp import DirectPathTemplate  # noqa: E402


def _x_of(d: Path, est) -> np.ndarray:
    with open(d / "gt.csv") as fh:
        gt = list(csv.DictReader(fh))
    gt_t = np.array([float(r["t_phone_ns"]) for r in gt])
    return np.interp(est["t_phone_ns"], gt_t, np.array([float(r["x"]) for r in gt]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="sessions/sim_acceptance")
    ap.add_argument("--model")
    ap.add_argument("--plots", default="docs/img")
    a = ap.parse_args()
    cfg = Config.load("configs/default.yaml" if Path("configs/default.yaml").exists() else None)
    out = Path(a.out)
    cal = out / "calibration"
    if not (out / "device_sim.npz").exists():
        simulate_session(cfg, "calibration", cal, seed=11, process=False)
        _calibrate_dp(cfg, cal, out / "device_sim.npz")
    tpl = DirectPathTemplate.load(out / "device_sim.npz")
    R: dict[str, list] = {k: [] for k in ("t1_mae", "t1_p90", "t1_cov", "t1_false_alarm", "t2_stop_err_cm",
                                           "t2_first_det_m", "t2_doorway_clear", "t3_det_ms", "t3_recover_ms",
                                           "t3_clear_after")}
    for seed in range(a.seeds):
        d = simulate_session(cfg, "corridor_walk", out / f"corridor_{seed}", seed, template=tpl, model_path=a.model)
        r = E.corridor(d, d / "gt_corridor.yaml", plot=seed == 0)
        s = evaluate_sim(d)
        R["t1_mae"].append(r["mae_both_m"] * 100)
        R["t1_p90"].append(r["p90_both_m"] * 100)
        R["t1_cov"].append(min(s["left_coverage"], s["right_coverage"]) * 100)
        R["t1_false_alarm"].append(s["front_false_alarm_rate"] * 100)
        d = simulate_session(cfg, "door_approach", out / f"door_{seed}", seed, template=tpl, model_path=a.model)
        r = E.door(d, 0.40, plot=seed == 0)
        R["t2_stop_err_cm"].append(abs(r["stop_error_cm"]) if r["stop_error_cm"] is not None else np.nan)
        R["t2_first_det_m"].append(r["first_detection_range_m"] or np.nan)
        d = simulate_session(cfg, "doorway_pass", out / f"doorway_{seed}", seed, template=tpl, model_path=a.model)
        _, est, _ = E.load(d)
        x = _x_of(d, est)
        sel = (x > 5.6) & (x < 7.0)
        df = est["d_front"][sel]
        R["t2_doorway_clear"].append(100 * float(np.mean(~np.isfinite(df) | (df > 1.0))))
        if seed == 0:
            E.door(d, doorway=True, plot=True)
        d = simulate_session(cfg, "dynamic_obstacle", out / f"obstacle_{seed}", seed, template=tpl, model_path=a.model)
        _, est, _ = E.load(d)
        t = (est["t_phone_ns"] - est["t_phone_ns"][0]) / 1e9
        df = est["d_front"]
        det = np.nonzero((t >= 4.4) & np.isfinite(df) & (df < 2.0))[0]
        rec = np.nonzero((t > 9.2) & ~np.isfinite(df))[0]
        R["t3_det_ms"].append(1000 * (t[det[0]] - 5.0) if len(det) else np.nan)
        R["t3_recover_ms"].append(1000 * (t[rec[0]] - 9.2) if len(rec) else np.nan)
        late = (t > 10.5) & (t < 13.5)
        R["t3_clear_after"].append(100 * float(np.mean(~np.isfinite(df[late]))))
        if seed == 0:
            plot_obstacle(d, est, t)
    if a.plots:
        p = Path(a.plots)
        p.mkdir(parents=True, exist_ok=True)
        for src, dst in ((out / "corridor_0/eval_corridor.png", "sim_test1_corridor.png"),
                         (out / "door_0/eval_door.png", "sim_test2_door.png"),
                         (out / "doorway_0/eval_doorway.png", "sim_test2_doorway.png"),
                         (out / "obstacle_0/eval_obstacle_sim.png", "sim_test3_obstacle.png")):
            if src.exists():
                shutil.copy(src, p / dst)
    names = {"t1_mae": "Test 1 wall MAE, both walls (cm)", "t1_p90": "Test 1 wall error p90 (cm)",
             "t1_cov": "Test 1 wall coverage, worse side (%)", "t1_false_alarm": "Test 1 phantom-obstacle rate (%)",
             "t2_stop_err_cm": "Test 2 closed door: |error| at the 40 cm stop (cm)",
             "t2_first_det_m": "Test 2 closed door: first detection range (m)",
             "t2_doorway_clear": "Test 2 open doorway: frames 'clear' within +-0.4/1.0 m of the door plane (%)",
             "t3_det_ms": "Test 3 detection delay after the person enters the path (ms)",
             "t3_recover_ms": "Test 3 recovery delay after the path clears (ms)",
             "t3_clear_after": "Test 3 frames 'clear' 1.3-4.3 s after recovery (%)"}
    print(f"| Metric (simulation, {a.seeds} seeds) | mean | min | max |\n|---|---|---|---|")
    summary = {}
    for k, v in R.items():
        v = np.array(v, float)
        summary[k] = {"mean": float(np.nanmean(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
                      "values": v.tolist()}
        print(f"| {names[k]} | {np.nanmean(v):.1f} | {np.nanmin(v):.1f} | {np.nanmax(v):.1f} |")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


def plot_obstacle(d: Path, est, t) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(d / "gt.csv") as fh:
        gt = list(csv.DictReader(fh))
    gt_t = (np.array([float(r["t_phone_ns"]) for r in gt]) - est["t_phone_ns"][0]) / 1e9
    gf = np.minimum(np.array([float(r["d_front"]) for r in gt]), 9)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(gt_t, np.where(gf < 9, gf, np.nan), "k--", lw=1.5, label="ground truth (person in path)")
    ax.plot(t, est["d_front"], color="#7c3aed", lw=2, label="fused frontal distance")
    ax.fill_between(t, 0, np.where(est["alert"] > 0, 3, 0), color="#fecaca", alpha=0.5, step="mid", label="alert")
    ax.set_ylim(0, 3)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("m")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    ax.set_title("Simulated Test 3 - person steps into the path ~1.5 m ahead, then leaves")
    fig.tight_layout()
    fig.savefig(d / "eval_obstacle_sim.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
