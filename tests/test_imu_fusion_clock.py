import numpy as np

from daredevil.clock import ClockSync
from daredevil.fusion import FrontCandidate, FrontTracker, LateralEKF, SideCandidate
from daredevil.imu import ImuProcessor
from daredevil.sim.scenarios import make_scenario, synth_imu


def test_imu_steps_orientation_speed(cfg):
    spec = make_scenario("corridor_walk", cfg, 0)
    imu = synth_imu(spec.traj, np.random.default_rng(1))
    p = ImuProcessor(cfg)
    speeds = []
    for k, t in enumerate(imu["t"]):
        tn = int(t * 1e9)
        p.push(2, tn, imu["gyro"][k])
        p.push(1, tn + 1000, imu["accel"][k])
        if 4 < t < 12:
            speeds.append(p.state.speed)
    assert abs(p.state.step_count - len(spec.traj.steps)) <= 1
    assert p.state.top_left is True and p.state.landscape
    assert abs(np.mean(speeds) - 1.0) < 0.25       # walking 1.0 m/s (default Weinberg K)


def test_lateral_ekf_converges_and_gates(cfg):
    ekf = LateralEKF(cfg)
    rng = np.random.default_rng(0)
    t = 0.0
    for k in range(60):
        t += 0.04
        ekf.predict(t, 1.0, 0.0, 0.0)
        side = "left" if k % 2 == 0 else "right"
        z = (0.6 if side == "left" else 1.2) + rng.normal(0, 0.01)
        c = {"left": [], "right": []}
        c[side] = [SideCandidate(z, 0.02, True)]
        if k % 5 == 0:                  # an outlier (e.g. torso echo labelled as a wall)
            c[side].append(SideCandidate(0.42, 0.02, True))
        ekf.update(t, c, 0.0)
    out = ekf.output(t)
    assert abs(out["d_left"] - 0.6) < 0.02 and abs(out["d_right"] - 1.2) < 0.02
    assert abs(out["width"] - 1.8) < 0.03


def test_front_tracker_confirm_and_recover(cfg):
    tr = FrontTracker(cfg)
    t = 0.0
    confirmed_at = cleared_at = None
    for k in range(100):
        t += 0.04
        cands = [FrontCandidate(1.5, 0.03, 25.0)] if 20 <= k < 60 else []
        out = tr.step(t, cands, 0.0, 0.0)
        if out["d_front"] is not None and confirmed_at is None:
            confirmed_at = k
        if confirmed_at is not None and out["d_front"] is None and cleared_at is None and k >= 60:
            cleared_at = k
    assert confirmed_at == 21                       # 2-of-3 confirmation: 2 frames (80 ms)
    assert cleared_at is not None and cleared_at - 60 <= 7  # dropped within ~280 ms


def test_doppler_bias_sign(cfg):
    tr = FrontTracker(cfg)
    up, down = tr.doppler_bias(0.8, 0), tr.doppler_bias(0.8, 1)
    assert up < 0 < down and abs(abs(up) - 0.045) < 0.002


def test_static_while_walking_becomes_clutter(cfg):
    tr = FrontTracker(cfg)
    t = 0.0
    shown = []
    for k in range(120):
        t += 0.04
        out = tr.step(t, [FrontCandidate(0.9, 0.03, 25.0)], 1.0, 0.0)   # constant range while walking
        shown.append(out["d_front"])
    assert all(v is None for v in shown[-40:])
    assert tr.clutter.is_clutter(0.9)


def test_clock_sync_offset_and_drift():
    cs = ClockSync()
    rng = np.random.default_rng(0)
    offset, drift = 5e9, 30e-6
    for k in range(120):
        t1 = int(k * 0.25e9)
        up, down = rng.exponential(2e6) + 1e6, rng.exponential(2e6) + 1e6
        t2 = int(t1 + offset + drift * t1 + up)
        t3 = t2 + 50_000
        t4 = int(t3 - offset - drift * t1 + down)
        cs.add(t1, t2, t3, t4)
    est = cs.offset_ns(int(25e9))
    true = offset + drift * 25e9
    assert abs(est - true) < 1.0e6            # better than 1 ms despite 2 ms mean jitter
    assert abs(cs.drift_ppm - 30) < 10
