"""Acceptance-style checks on simulated walks (Tests 1-3 geometry).

These numbers validate the *software chain* (sync -> DSP -> estimators -> fusion
-> evaluation tools) against exact simulator ground truth.  They are NOT the
field results the assignment asks for; those come from the real recordings.
"""
import numpy as np

from daredevil import evaluate as E
from daredevil.cli import evaluate_sim


def test_test1_corridor_mae(sim_sessions):
    d = sim_sessions["corridor_walk"]
    res = E.corridor(d, d / "gt_corridor.yaml", plot=True)
    assert res["mae_both_m"] < 0.05
    for seg in res["segments"]:
        assert seg["coverage_left"] > 0.9 and seg["coverage_right"] > 0.9
    sim = evaluate_sim(d)
    assert sim["left_coverage"] > 0.9 and sim["right_coverage"] > 0.9
    assert sim["front_false_alarm_rate"] < 0.02            # no phantom obstacles in a clear corridor
    assert (d / "eval_corridor.png").exists()


def test_test2_closed_door_countdown(sim_sessions):
    d = sim_sessions["door_approach"]
    res = E.door(d, stop_distance=0.40, plot=True)
    assert res["stop_estimate_m"] is not None and abs(res["stop_error_cm"]) < 6
    _, est, _ = E.load(d)
    t = (est["t_phone_ns"] - est["t_phone_ns"][0]) / 1e9
    sel = (t > 3.5) & (t < 6.0) & np.isfinite(est["d_front"])      # walking toward the door
    assert sel.sum() > 30
    assert np.corrcoef(t[sel], est["d_front"][sel])[0, 1] < -0.95  # monotone countdown


def test_test2_open_doorway_clearance(sim_sessions):
    d = sim_sessions["doorway_pass"]
    _, est, _ = E.load(d)
    with open(d / "gt.csv") as fh:
        import csv
        gt = list(csv.DictReader(fh))
    gx = np.array([float(r["x"]) for r in gt])
    gt_t = np.array([float(r["t_phone_ns"]) for r in gt])
    x = np.interp(est["t_phone_ns"], gt_t, gx)
    # passing through the doorway (door plane at x = 6.0 m): nothing in the path within 1 m
    sel = (x > 5.6) & (x < 7.0)
    df = est["d_front"][sel]
    assert np.mean(~np.isfinite(df) | (df > 1.0)) > 0.9


def test_test3_dynamic_obstacle(sim_sessions):
    d = sim_sessions["dynamic_obstacle"]
    _, est, _ = E.load(d)
    t = (est["t_phone_ns"] - est["t_phone_ns"][0]) / 1e9
    df = est["d_front"]
    # person steps in at t=5.0 s (fully in path at ~5.0 s), leaves at 8.6 s (gone by ~9.2 s)
    det = np.nonzero((t >= 4.4) & np.isfinite(df) & (df < 2.0))[0]
    assert len(det) and t[det[0]] - 5.0 < 0.8               # detected within 0.8 s
    rec = np.nonzero((t > 9.2) & ~np.isfinite(df))[0]
    assert len(rec) and t[rec[0]] - 9.2 < 0.8               # recovers within 0.8 s of the path clearing
    late = (t > 10.5) & (t < 13.5)
    assert np.mean(~np.isfinite(df[late])) > 0.9            # and stays clear


def test_latency_report(sim_sessions):
    rows = E.latency(sim_sessions["corridor_walk"])
    assert rows["matched_filter_ms"]["p50"] < 15
    assert rows["filter_ms"]["p50"] < 5
