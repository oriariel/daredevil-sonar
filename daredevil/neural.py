"""Neural acoustic-inertial estimator: shared feature definition + ONNX runtime.

Network contract (``training/model.py`` must match; enforced by the feature hash)::

    input  "acoustic" float32 [B, 4*K, R]   K frames (oldest -> newest), per frame the rows
                                            [left-mic abs, right-mic abs, left-mic diff, right-mic diff]
                                            scaled to [0, 1]; R range bins (160 x 2.5 cm)
    input  "aux"      float32 [B, A]        IMU + frame descriptors (see aux_features)
    output "logits"   float32 [B, 3, R+1]   per target (left wall, right wall, front obstacle):
                                            a categorical distribution over range bins plus a
                                            final "absent / out of range" class

The distributional head gives, per target, a presence probability, a distance
and a calibrated uncertainty (the spread of the distribution) that becomes the
Kalman measurement noise.  Range-bin classification with Gaussian label
smoothing trains more robustly than direct regression for multi-modal echo
data and degrades gracefully (a broad distribution = "not sure").
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .imu import IMU_FEATURES, ImuState

TARGETS = ("left", "right", "front")
AUX_FEATURES = IMU_FEATURES + 2
EMITTER_CODE = {"left_end": -1.0, "both": 0.0, "right_end": 1.0}


def aux_features(imu: ImuState | np.ndarray, polarity: int, emitter: str) -> np.ndarray:
    """Normalised auxiliary vector: IMU features + newest-frame polarity + emitter end."""
    f = imu.features() if isinstance(imu, ImuState) else np.asarray(imu, np.float32)
    scale = np.array([1, 1, 1, 0.5, 0.5, 1 / 3.0, 1, 1], np.float32)
    return np.concatenate([f * scale, [float(polarity), EMITTER_CODE.get(emitter, 0.0)]]).astype(np.float32)


def frame_rows(abs_db: np.ndarray, diff_db: np.ndarray, cfg: Config) -> np.ndarray:
    """Canonical [2, R] abs + diff profiles -> [4, R] normalised network rows."""
    d = cfg.dsp
    return np.concatenate([abs_db / d.db_ceiling, diff_db / d.diff_ceiling_db], 0).astype(np.float32)


class FeatureHistory:
    def __init__(self, cfg: Config):
        self.K = cfg.neural.history
        self.buf: deque = deque(maxlen=self.K)

    def push(self, rows: np.ndarray) -> np.ndarray:
        self.buf.append(rows)
        frames = list(self.buf)
        while len(frames) < self.K:
            frames.insert(0, frames[0])
        return np.concatenate(frames, 0)          # [4K, R]

    @property
    def warm(self) -> bool:
        return len(self.buf) == self.K


@dataclass
class TargetEstimate:
    presence: float
    distance: float
    sigma: float


def decode_logits(logits: np.ndarray, bin_centers: np.ndarray, bin_m: float,
                  local_window: int = 6) -> dict[str, TargetEstimate]:
    """[3, R+1] logits -> presence, local-soft-argmax distance and sigma per target."""
    out = {}
    for i, name in enumerate(TARGETS):
        z = logits[i].astype(np.float64)
        p = np.exp(z - z.max())
        p /= p.sum()
        presence = 1.0 - p[-1]
        pb = p[:-1]
        k = int(np.argmax(pb))
        lo, hi = max(k - local_window, 0), min(k + local_window + 1, len(pb))
        w = pb[lo:hi]
        if w.sum() <= 0:
            out[name] = TargetEstimate(float(presence), float(bin_centers[k]), 1.0)
            continue
        w = w / w.sum()
        r = bin_centers[lo:hi]
        mu = float(np.sum(w * r))
        var = float(np.sum(w * (r - mu) ** 2)) + bin_m ** 2 / 12.0
        out[name] = TargetEstimate(float(presence), mu, float(np.sqrt(var)))
    return out


class NeuralEstimator:
    def __init__(self, cfg: Config, model_path: str | Path):
        import onnxruntime as ort                  # runtime dependency only when a model is used
        self.cfg = cfg
        model_path = Path(model_path)
        meta_path = model_path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        want = cfg.feature_hash()
        if self.meta.get("feature_hash") and self.meta["feature_hash"] != want:
            raise ValueError(f"model {model_path.name} was trained with feature hash "
                             f"{self.meta['feature_hash']} but the server config gives {want}; "
                             "re-train or use the training config")
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
        self.history = FeatureHistory(cfg)
        d = cfg.dsp
        self.bin_centers = (np.arange(d.n_bins()) + 0.5) * d.range_bin_m
        self.last_ms = 0.0

    def __call__(self, abs_db_c: np.ndarray, diff_db_c: np.ndarray, imu: ImuState, polarity: int,
                 emitter: str) -> dict[str, TargetEstimate]:
        x = self.history.push(frame_rows(abs_db_c, diff_db_c, self.cfg))[None]
        aux = aux_features(imu, polarity, emitter)[None]
        t0 = time.perf_counter()
        logits = self.session.run(["logits"], {"acoustic": x, "aux": aux})[0][0]
        self.last_ms = (time.perf_counter() - t0) * 1e3
        return decode_logits(logits, self.bin_centers, self.cfg.dsp.range_bin_m,
                             self.cfg.neural.local_window_bins)
