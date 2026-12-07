import numpy as np

from daredevil.calibration import find_self_clutter, stereo_diagnostics
from daredevil.chirp import ChirpBank
from daredevil.dsp import AudioRing, CIRProcessor, FrameSynchronizer, parabolic_peak
from daredevil.geometry import PhoneGeometry, canonical_channel_order, detect_emitter, top_end_is_left


def test_ring_gap_and_reorder():
    r = AudioRing(2, 1000)
    a = np.ones((100, 2), np.int16) * 1000
    r.write(0, a)
    r.write(200, a)                    # gap 100..199
    r.write(100, a)                    # late packet fills the gap
    x, vf = r.read(0, 300)
    assert vf == 1.0 and np.allclose(x, 1000 / 32768)
    r.write(500, a)                    # unfilled gap 300..499
    assert r.valid_fraction(300, 500) == 0.0
    _, vf = r.read(250, 550)
    assert abs(vf - 100 / 300) < 1e-9        # 250-299 and 500-549 valid


def test_parabolic_peak():
    env = np.array([0.0, 1.0, 3.0, 2.0, 0.0])
    assert 2.0 < parabolic_peak(env, 2) < 2.5
    assert parabolic_peak(env, 1) == 1.0     # not a local maximum -> no extrapolation


def _frames(cfg, audio, drop_every=0):
    bank = ChirpBank(cfg)
    ring = AudioRing(2, 48000 * 6)
    sync = FrameSynchronizer(cfg, bank)
    out = []
    for k, i in enumerate(range(0, len(audio) - 240 + 1, 240)):
        if drop_every and k % drop_every == 0 and k > 50:
            continue
        ring.write(i, audio[i:i + 240])
        while (fw := sync.step(ring)) is not None:
            out.append(fw)
    return out, sync


def test_sync_locks_on_direct_path(cfg, sim_device):
    from daredevil.sim.scenarios import make_scenario, render_session
    sess = render_session(make_scenario("calibration", cfg, 0), cfg, seed=3, device=sim_device)
    frames, sync = _frames(cfg, sess.audio)
    assert sync.reacquisitions == 1
    starts = np.array([f.start + f.dp_lag.min() for f in frames])
    # one frame per chirp period, locked to the true emission instants (sim t_play0 = 0.1234 s)
    assert np.allclose(np.diff(starts), 1920, atol=0.6)
    expected = 0.1234 * 48000 + np.arange(len(starts)) * 1920
    off = starts - expected[: len(starts)]
    assert np.all(np.abs(off - np.median(off)) < 0.6) and abs(np.median(off)) < 6
    assert all(f.lock_quality_db > 40 for f in frames)


def test_sync_survives_packet_loss(cfg, sim_device):
    from daredevil.sim.scenarios import make_scenario, render_session
    sess = render_session(make_scenario("calibration", cfg, 0), cfg, seed=3, device=sim_device)
    frames, sync = _frames(cfg, sess.audio, drop_every=37)
    valid = [f.valid_fraction >= 0.95 for f in frames]
    assert np.mean(valid) > 0.6 and sync.reacquisitions <= 2


def test_calibration_template_beats_clean(cfg, sim_device, template):
    from daredevil.sim.scenarios import make_scenario, render_session
    sess = render_session(make_scenario("corridor_walk", cfg, 0), cfg, seed=1, device=sim_device)
    frames, sync = _frames(cfg, sess.audio[: 48000 * 4])
    bank = ChirpBank(cfg)
    res = {}
    for name, tpl in (("clean", None), ("template", template)):
        cir = CIRProcessor(cfg, bank, sync, tpl)
        geom = PhoneGeometry.for_emitters(cfg, "both")
        cir.set_dp_lengths(geom.direct_path_lengths())
        res[name] = np.median([cir.process(f).residual_dp_db for f in frames[3:]])
    assert res["template"] < res["clean"] - 15
    assert res["template"] < -55
    # the user's torso (0.42 m behind the phone in the simulator) is found as self-clutter
    assert any(abs(r - 0.42) < 0.05 for r in template.self_clutter)
    assert template.report["pseudo_stereo_suspected"] is False


def test_find_self_clutter():
    frames = [[0.42, 1.3], [0.43], [0.41, 2.0], [0.9]]
    assert find_self_clutter(frames, min_frac=0.5) == [0.42]


def test_pseudo_stereo_detected():
    a = np.random.default_rng(0).integers(-1000, 1000, (5000, 1)).astype(np.int16)
    assert stereo_diagnostics([], np.hstack([a, a]))["pseudo_stereo_suspected"]


def test_geometry(cfg):
    g = PhoneGeometry.for_emitters(cfg, "left_end")
    b = cfg.geometry.mic_baseline_m
    assert np.isclose(g.expected_delta("left"), b / 2) and np.isclose(g.expected_delta("right"), -b / 2)
    # invert the image-source relation
    D = 0.8
    r = D + g.side_offsets("left")
    assert np.isclose(g.distance_from_ranges("left", r), D)
    assert detect_emitter(np.array([100.0, 117.0]), cfg) == "left_end"
    assert detect_emitter(np.array([117.0, 100.0]), cfg) == "right_end"
    assert detect_emitter(np.array([100.0, 100.5]), cfg) == "both"
    # level contrast wins over a noisy far-mic lag (S26 down-sweep: far mic 29 dB down, lag garbage)
    assert detect_emitter(np.array([86.0, 100.0]), cfg, np.array([0.002, 0.06])) == "right_end"
    assert detect_emitter(np.array([100.0, 117.0]), cfg, np.array([0.3, 0.3])) == "left_end"
    assert canonical_channel_order(0, True) == [0, 1] and canonical_channel_order(0, False) == [1, 0]
    assert top_end_is_left(np.array([9.8, 0.1, 0.3])) is True
    assert top_end_is_left(np.array([-9.8, 0.1, 0.3])) is False
    # screen toward the path: the same gravity reading means the top edge is on the user's right
    assert top_end_is_left(np.array([9.8, 0.1, 0.3]), screen_faces_user=False) is False
    assert top_end_is_left(np.array([0.1, 9.8, 0.3])) is None      # portrait
