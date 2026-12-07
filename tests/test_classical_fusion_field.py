"""Regression tests for behaviour found on the real Galaxy S26 (Nov 2026 field sessions)."""
import numpy as np

from daredevil.classical import ClassicalEstimator
from daredevil.config import Config
from daredevil.fusion import LateralEKF, SideCandidate
from daredevil.geometry import PhoneGeometry


def _profile(cfg, peaks_by_mic):
    n = cfg.dsp.n_bins()
    r = (np.arange(n) + 0.5) * cfg.dsp.range_bin_m
    prof = np.zeros((2, n))
    for mic, peaks in enumerate(peaks_by_mic):
        for rr, db in peaks:
            prof[mic] = np.maximum(prof[mic], db * np.exp(-0.5 * ((r - rr) / 0.03) ** 2))
    return prof


def test_single_mic_wall_and_corner_rejection():
    cfg = Config.load(None, {"geometry": {"phone_height_m": 1.2, "ceiling_height_m": 2.55, "mic_baseline_m": 0.15}})
    est = ClassicalEstimator(cfg)
    geom = PhoneGeometry.for_emitters(cfg, "left_end")
    D = 1.0
    o = geom.side_offsets("left")
    corner = float(np.hypot(D, 1.35))
    # flat wall heard by the emitting-end mic only (14 dB); its ceiling corner on both mics (20 dB)
    prof = _profile(cfg, [[(D + o[0], 14.0), (corner + o[0], 20.0)], [(corner + o[1], 18.0)]])
    out = est(prof, geom)
    left = [d.distance for d in out.side_candidates["left"]]
    assert left and abs(left[0] - D) < 0.03, left
    assert all(abs(z - corner) > 0.08 for z in left), left       # corner removed


def test_range_offset_applied():
    cfg = Config.load(None, {"geometry": {"range_offset_m": 0.05}})
    est = ClassicalEstimator(cfg)
    geom = PhoneGeometry.for_emitters(cfg, "left_end")
    o = geom.side_offsets("left")
    prof = _profile(cfg, [[(0.8 + o[0] + 0.05, 25.0)], [(0.8 + o[1] + 0.05, 22.0)]])
    left = est(prof, geom).side_candidates["left"]
    assert left and abs(left[0].distance - 0.8) < 0.02


def test_ekf_starts_with_one_wall_and_stays_positive():
    cfg = Config.load(None, {})
    ekf = LateralEKF(cfg)
    t = 0.0
    for _ in range(20):                       # only the left wall is ever seen
        t += 0.04
        ekf.predict(t, 0.0, 0.0, 0.0)
        ekf.update(t, {"left": [SideCandidate(0.9, 0.02, True)], "right": []}, 0.0)
    out = ekf.output(t)
    assert out["d_left"] is not None and abs(out["d_left"] - 0.9) < 0.02
    assert out["d_right"] is None
    for _ in range(10):                       # the right wall appears later
        t += 0.04
        ekf.predict(t, 0.0, 0.0, 0.0)
        ekf.update(t, {"left": [SideCandidate(0.9, 0.02, True)], "right": [SideCandidate(1.6, 0.02, True)]}, 0.0)
    out = ekf.output(t)
    assert abs(out["d_left"] - 0.9) < 0.03 and abs(out["d_right"] - 1.6) < 0.03


def test_ekf_does_not_lock_onto_corner():
    cfg = Config.load(None, {"geometry": {"phone_height_m": 1.2, "ceiling_height_m": 2.55}})
    ekf = LateralEKF(cfg)
    corner = float(np.hypot(1.6, 1.35))
    t = 0.0
    for i in range(30):                        # wall in 40 % of frames, its corner in all of them
        t += 0.04
        right = [SideCandidate(corner, 0.03, True)] + ([SideCandidate(1.6, 0.03, True)] if i % 5 < 2 else [])
        ekf.predict(t, 0.0, 0.0, 0.0)
        ekf.update(t, {"left": [SideCandidate(1.0, 0.02, True)], "right": right}, 0.0)
    assert abs(ekf.predicted("right")[0] - 1.6) < 0.05
