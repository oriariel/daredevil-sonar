import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
pytest.importorskip("onnxruntime")
from onnx_proxy import build_architecture_proxy, build_constant_model  # noqa: E402

from daredevil.neural import AUX_FEATURES, FeatureHistory, aux_features, decode_logits  # noqa: E402


def test_decode_logits():
    R = 160
    c = (np.arange(R) + 0.5) * 0.025
    lg = np.full((3, R + 1), -20.0)
    lg[0, 23] = lg[0, 24] = 10.0           # left: two equal bins -> midpoint 0.6 m
    lg[1, 47] = 10.0                       # right: 1.1875 m
    lg[2, R] = 10.0                        # front: absent
    out = decode_logits(lg, c, 0.025)
    assert abs(out["left"].distance - 0.6) < 1e-6 and out["left"].presence > 0.99
    assert abs(out["right"].distance - c[47]) < 1e-6 and out["right"].sigma < 0.01
    assert out["front"].presence < 0.01


def test_history_and_aux(cfg):
    h = FeatureHistory(cfg)
    x = h.push(np.ones((4, 160), np.float32))
    assert x.shape == (32, 160) and not h.warm
    from daredevil.imu import ImuState
    a = aux_features(ImuState(), 1, "right_end")
    assert a.shape == (AUX_FEATURES,) and a[-1] == 1.0 and a[-2] == 1.0


def _write(tmp_path, data, cfg, name):
    p = tmp_path / name
    p.write_bytes(data)
    p.with_suffix(".json").write_text(json.dumps({"feature_hash": cfg.feature_hash()}))
    return p


def test_architecture_proxy_runs(tmp_path, cfg):
    import onnxruntime as ort
    p = _write(tmp_path, build_architecture_proxy(cfg.neural.history, cfg.dsp.n_bins(), AUX_FEATURES), cfg, "proxy.onnx")
    s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    out = s.run(["logits"], {"acoustic": np.random.rand(2, 32, 160).astype(np.float32),
                             "aux": np.random.rand(2, AUX_FEATURES).astype(np.float32)})[0]
    assert out.shape == (2, 3, 161) and np.isfinite(out).all()


def test_pipeline_neural_mode_end_to_end(tmp_path, cfg, sim_sessions, template):
    """A model that always says 'left 0.6 m, right 1.2 m, no obstacle' must come out of the fused state."""
    from daredevil.session import replay
    R = cfg.dsp.n_bins()
    bias = np.full((3, R + 1), -15.0, np.float32)
    bias[0, 24] = 15                       # bin centre 0.6125 m
    bias[1, 48] = 15                       # bin centre 1.2125 m
    bias[2, R] = 15
    p = _write(tmp_path, build_constant_model(cfg.neural.history, R, AUX_FEATURES, bias), cfg, "const.onnx")
    c = cfg.copy()
    c.neural.mode = "neural"
    pl, outs = replay(sim_sessions["corridor_walk"], c, template=template, model_path=str(p))
    assert pl.mode == "neural"
    last = outs[-1].state
    assert abs(last["fused"]["d_left"] - 0.6125) < 0.01 and abs(last["fused"]["d_right"] - 1.2125) < 0.01
    assert last["fused"]["d_front"] is None
    assert last["nn"]["left"]["p"] > 0.99 and last["latency"]["neural_ms"] > 0


def test_feature_hash_mismatch_rejected(tmp_path, cfg):
    from daredevil.neural import NeuralEstimator
    p = tmp_path / "m.onnx"
    p.write_bytes(build_constant_model(8, 160, AUX_FEATURES, np.zeros((3, 161), np.float32)))
    p.with_suffix(".json").write_text(json.dumps({"feature_hash": "deadbeef0000"}))
    with pytest.raises(ValueError, match="feature hash"):
        NeuralEstimator(cfg, p)
