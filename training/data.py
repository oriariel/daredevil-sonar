"""Dataset building and sample assembly (numpy only; no torch import).

``build`` replays a session through the *live* pipeline code (same DSP, same
calibration, same feature normalisation -> no train/serve skew), collects the
canonical per-frame network rows + aux vector, and attaches labels:

* simulated sessions: exact geometry from ``gt.csv``;
* real COLLECT sessions: camera pseudo-labels from ``labels.csv`` (written by
  training/autolabel.py), matched to each chirp frame by phone timestamp.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from daredevil.config import Config
from daredevil.neural import AUX_FEATURES, aux_features, frame_rows

TARGETS = ("left", "right", "front")


def session_features(session: Path, cfg: Config, template=None) -> dict:
    from daredevil.session import replay
    _, outs = replay(session, cfg, template=template)
    rows = np.stack([frame_rows(o.canonical_abs, o.canonical_diff, cfg) for o in outs]).astype(np.float16)
    aux = np.stack([aux_features(o.aux_imu, o.polarity, o.emitter) for o in outs]).astype(np.float32)
    return {"rows": rows, "aux": aux, "t": np.array([o.t_phone_ns for o in outs], np.int64),
            "frame_valid": np.array([o.valid for o in outs]),
            "yaw_rate": np.array([o.aux_imu.yaw_rate for o in outs], np.float32)}


def _read(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def labels_from_gt(session: Path, t: np.ndarray, max_dt_ns: float = 25e6) -> tuple:
    g = _read(session / "gt.csv")
    gt_t = np.array([float(r["t_phone_ns"]) for r in g])
    idx = np.clip(np.searchsorted(gt_t, t), 1, len(gt_t) - 1)
    idx = np.where(np.abs(gt_t[idx - 1] - t) < np.abs(gt_t[idx] - t), idx - 1, idx)
    near = np.abs(gt_t[idx] - t) < max_dt_ns
    dist = np.full((len(t), 3), np.nan, np.float32)
    present = np.zeros((len(t), 3), bool)
    for j, k in enumerate(TARGETS):
        pres = np.array([g[i][f"{k}_present"] == "True" for i in idx])
        d = np.array([float(g[i][f"d_{k}"]) for i in idx])
        present[:, j] = pres
        dist[:, j] = np.where(pres, d, np.nan)
    valid = np.repeat(near[:, None], 3, 1)
    return dist, present, valid


def labels_from_camera(session: Path, t: np.ndarray, yaw_rate: np.ndarray, max_dt_ns: float = 120e6,
                       max_yaw_rate: float = 1.0) -> tuple:
    L = _read(session / "labels.csv")
    lt = np.array([float(r["t_capture_ns"]) for r in L])
    idx = np.clip(np.searchsorted(lt, t), 1, len(lt) - 1)
    idx = np.where(np.abs(lt[idx - 1] - t) < np.abs(lt[idx] - t), idx - 1, idx)
    near = (np.abs(lt[idx] - t) < max_dt_ns) & (np.abs(yaw_rate) < max_yaw_rate)
    dist = np.full((len(t), 3), np.nan, np.float32)
    present = np.zeros((len(t), 3), bool)
    valid = np.zeros((len(t), 3), bool)
    for j, k in enumerate(TARGETS):
        d = np.array([float(L[i][f"d_{k}"]) for i in idx])
        pres = np.array([L[i][f"{k}_present"] == "True" for i in idx])
        ok = np.array([L[i][f"{k}_valid"] == "True" for i in idx])
        present[:, j] = pres
        dist[:, j] = np.where(pres, d, np.nan)
        valid[:, j] = ok & near
    return dist, present, valid


def build(session: Path, out_dir: Path, cfg: Config, template=None) -> Path | None:
    session = Path(session)
    if (session / "gt.csv").exists():
        source = "sim"
    elif (session / "labels.csv").exists():
        source = "camera"
    else:
        print(f"skip {session}: no gt.csv / labels.csv")
        return None
    f = session_features(session, cfg, template)
    if source == "sim":
        dist, present, valid = labels_from_gt(session, f["t"])
    else:
        dist, present, valid = labels_from_camera(session, f["t"], f["yaw_rate"])
    valid &= f["frame_valid"][:, None]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{session.name}.npz"
    np.savez_compressed(out, rows=f["rows"], aux=f["aux"], t=f["t"], dist=dist, present=present, valid=valid,
                        source=source, feature_hash=cfg.feature_hash())
    print(f"{session.name}: {len(f['t'])} frames ({source}), valid L/R/F = "
          f"{valid.mean(0).round(2).tolist()}, present = {present.mean(0).round(2).tolist()}")
    return out


# ---------------------------------------------------------- sample assembly
class SessionArrays:
    def __init__(self, path: Path):
        z = np.load(path, allow_pickle=False)
        self.name = Path(path).stem
        self.rows = z["rows"]
        self.aux = z["aux"]
        self.dist = z["dist"]
        self.present = z["present"]
        self.valid = z["valid"]
        self.source = str(z["source"])
        self.feature_hash = str(z["feature_hash"])

    def __len__(self) -> int:
        return len(self.rows)


def stack_history(rows: np.ndarray, i: int, K: int) -> np.ndarray:
    """[N, 4, R] -> [4K, R] for frame i (oldest first), padding with the first frame."""
    idx = np.clip(np.arange(i - K + 1, i + 1), 0, None)
    return rows[idx].reshape(-1, rows.shape[-1]).astype(np.float32)


def mirror(acoustic: np.ndarray, aux: np.ndarray, dist: np.ndarray, present: np.ndarray, valid: np.ndarray):
    """Left/right mirror augmentation: swap the two microphones and the two walls.

    Rows per frame are [L abs, R abs, L diff, R diff]; in the mirrored world the
    yaw rate, the emitter end and the which-end-is-left gravity component flip sign.
    """
    a = acoustic.reshape(-1, 4, acoustic.shape[-1])[:, [1, 0, 3, 2]].reshape(acoustic.shape)
    x = aux.copy()
    x[0] = -x[0]                    # g_x: which phone end points left
    x[4] = -x[4]                    # yaw rate
    x[AUX_FEATURES - 1] = -x[AUX_FEATURES - 1]   # emitter end
    sw = [1, 0, 2]
    return a, x, dist[sw], present[sw], valid[sw]


def augment(acoustic, aux, dist, present, valid, rng: np.random.Generator):
    if rng.random() < 0.5:
        acoustic, aux, dist, present, valid = mirror(acoustic, aux, dist, present, valid)
    acoustic = acoustic.copy()
    K = acoustic.shape[0] // 4
    fr = acoustic.reshape(K, 4, -1)
    fr[:, :2] = np.clip(fr[:, :2] + rng.normal(0, 0.05), 0, 1)        # +-3 dB overall gain
    fr += rng.normal(0, 0.01, fr.shape).astype(np.float32)
    if rng.random() < 0.15:                                              # a lost / invalid frame
        fr[rng.integers(K - 1)] = 0
    return np.clip(fr, 0, 1).reshape(acoustic.shape), aux, dist, present, valid
