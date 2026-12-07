"""Dataset building / sample assembly (numpy side of training; torch is not needed here)."""
import numpy as np

from daredevil.neural import AUX_FEATURES
from training.data import SessionArrays, augment, build, mirror, stack_history


def test_build_from_sim_session(tmp_path, cfg, template, sim_sessions):
    out = build(sim_sessions["corridor_walk"], tmp_path / "ds", cfg, template)
    s = SessionArrays(out)
    assert s.rows.shape[1:] == (4, cfg.dsp.n_bins()) and s.aux.shape[1] == AUX_FEATURES
    assert s.source == "sim" and s.feature_hash == cfg.feature_hash()
    assert s.valid.mean() > 0.9 and s.present[:, :2].mean() > 0.95 and s.present[:, 2].mean() < 0.05
    d = s.dist[s.present[:, 0], 0]
    assert 0.4 < np.nanmin(d) < 0.5 and 1.3 < np.nanmax(d) < 1.4        # left lane .. right lane
    x = stack_history(s.rows, 3, cfg.neural.history)
    assert x.shape == (4 * cfg.neural.history, cfg.dsp.n_bins())
    assert np.array_equal(x[:4], s.rows[0].astype(np.float32))          # padded with the first frame
    assert np.array_equal(x[-4:], s.rows[3].astype(np.float32))


def test_mirror_is_involution():
    rng = np.random.default_rng(0)
    a = rng.random((32, 160)).astype(np.float32)
    x = rng.random(AUX_FEATURES).astype(np.float32)
    d = np.array([0.5, 1.2, np.nan], np.float32)
    p = np.array([True, True, False])
    v = np.array([True, False, True])
    a2, x2, d2, p2, v2 = mirror(a, x, d, p, v)
    assert np.array_equal(a2[0], a[1]) and np.array_equal(a2[2], a[3])
    assert d2[0] == 1.2 and d2[1] == 0.5 and not v2[0] and v2[1]
    back = mirror(a2, x2, d2, p2, v2)
    assert np.array_equal(back[0], a) and np.allclose(back[1], x)
    aa = augment(a, x, d, p, v, rng)[0]
    assert aa.shape == a.shape and aa.min() >= 0 and aa.max() <= 1
