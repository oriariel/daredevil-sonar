"""Offline self-supervised pseudo-labelling of COLLECT-mode walks with a metric depth network.

    python -m training.autolabel sessions/2026..._abcd1234 [more sessions] \
        --model-id depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf --every 2 --overlays

For every camera frame recorded in ``<session>/frames/`` (COLLECT mode only;
the camera is never used in LIVE mode) this writes ``<session>/labels.csv``
with left/right wall distances, frontal clearance, presence and validity
flags, computed by :mod:`training.geometry_from_depth`.

Depth backend: Depth Anything V2 *metric indoor* checkpoints through Hugging
Face ``transformers`` (Small runs ~3-6 fps on a laptop CPU, Large is the most
accurate on a GPU).  Any model that returns metric depth in metres can be
plugged in by implementing ``DepthBackend.__call__`` (e.g. Metric3D v2).
Check the model card / licence of the checkpoint you use.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from daredevil.session import load_audio_imu  # noqa: E402
from training.geometry_from_depth import (LabelConfig, labels_from_depth, rotate_k90, up_in_camera,  # noqa: E402
                                          upright_turns)


class DepthBackend:
    def __init__(self, model_id: str, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """uint8 HxWx3 -> metric depth HxW (metres)."""
        torch = self.torch
        inputs = self.proc(images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            pred = self.model(**inputs).predicted_depth           # [1, h, w]
        depth = torch.nn.functional.interpolate(pred[:, None], size=rgb.shape[:2], mode="bilinear",
                                                align_corners=False)[0, 0]
        return depth.float().cpu().numpy()


def gravity_lookup(session: Path):
    """t_ns -> unit 'up' vector in device axes, from the low-passed accelerometer."""
    data = load_audio_imu(session)
    imu = data["imu"]
    if not imu:
        raise ValueError(f"{session}: no IMU data")
    sel = imu["sensor"] == 1
    t = imu["t_ns"][sel]
    a = imu["xyz"][sel].astype(float)
    k = 40                                                     # ~0.2 s moving average at 200 Hz
    a = np.stack([np.convolve(a[:, i], np.ones(k) / k, mode="same") for i in range(3)], 1)

    def up(t_ns: int) -> np.ndarray | None:
        i = int(np.searchsorted(t, t_ns))
        if i <= 0 or i >= len(t) or abs(t[min(i, len(t) - 1)] - t_ns) > 50e6:
            return None
        v = a[i]
        return v / np.linalg.norm(v)
    return up


def label_session(session: Path, depth: DepthBackend, cfg: LabelConfig, every: int = 1, overlays: bool = False) -> int:
    from PIL import Image
    fdir = session / "frames"
    with open(fdir / "frames.csv") as fh:
        rows = list(csv.DictReader(fh))
    up_at = gravity_lookup(session)
    out_rows = []
    odir = session / "label_overlays"
    if overlays:
        odir.mkdir(exist_ok=True)
    for n, r in enumerate(rows[::every]):
        t = int(r["t_capture_ns"])
        up_dev = up_at(t)
        if up_dev is None:
            continue
        img = np.asarray(Image.open(fdir / r["file"]).convert("RGB"))
        K = (float(r["fx"]), float(r["fy"]), float(r["cx"]), float(r["cy"]))
        # 1. buffer -> device natural orientation (ImageAnalysis targetRotation = ROTATION_0)
        img_nat, K_nat = rotate_k90(img, K, int(r["rotation_deg"]) // 90)
        up_cam = up_in_camera(up_dev)
        # 2. run the depth network on a gravity-upright image, rotate the depth back
        k_up = upright_turns(up_cam)
        img_up, _ = rotate_k90(img_nat, K_nat, k_up)
        d_up = depth(np.ascontiguousarray(img_up))
        d_nat, _ = rotate_k90(d_up, K_nat, (4 - k_up) % 4)
        lab = labels_from_depth(d_nat, K_nat, up_cam, top_is_left=bool(up_dev[0] > 0), cfg=cfg, seed=n)
        out_rows.append({"t_capture_ns": t, **{k: getattr(lab, k) for k in lab.__dataclass_fields__}})
        if overlays and n % 5 == 0:
            _overlay(odir / f"{t}.jpg", img_up, d_up, lab)
    with open(session / "labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out_rows[0].keys()) if out_rows else ["t_capture_ns"])
        w.writeheader()
        w.writerows(out_rows)
    stats = {k: float(np.mean([r[k] for r in out_rows])) for k in ("left_valid", "right_valid", "front_valid", "floor_ok")} if out_rows else {}
    stats["frames"] = len(out_rows)
    stats["scale_median"] = float(np.median([r["scale"] for r in out_rows])) if out_rows else None
    (session / "labels_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"{session.name}: {len(out_rows)} labelled frames {stats}")
    return len(out_rows)


def _overlay(path: Path, img: np.ndarray, depth: np.ndarray, lab) -> None:
    from PIL import Image, ImageDraw
    d = np.clip(depth / 5.0, 0, 1)
    dep = (np.stack([d, d, d], -1) * 255).astype(np.uint8)
    both = np.concatenate([img, dep], 1)
    im = Image.fromarray(both)
    dr = ImageDraw.Draw(im)
    dr.text((8, 8), f"L {lab.d_left:.2f} ({'ok' if lab.left_valid else '-'})  R {lab.d_right:.2f} "
                    f"({'ok' if lab.right_valid else '-'})  F {lab.d_front:.2f} ({'ok' if lab.front_valid else '-'}) "
                    f"scale {lab.scale:.2f}", fill=(255, 255, 0))
    im.save(path, quality=80)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--model-id", default="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
    ap.add_argument("--device")
    ap.add_argument("--every", type=int, default=1, help="label every N-th camera frame")
    ap.add_argument("--phone-height", type=float, default=1.25)
    ap.add_argument("--camera-offset", type=float, default=0.05,
                    help="camera distance from the phone centre along the long axis, + toward the top edge (m)")
    ap.add_argument("--overlays", action="store_true")
    a = ap.parse_args()
    backend = DepthBackend(a.model_id, a.device)
    cfg = LabelConfig(phone_height_m=a.phone_height, camera_offset_m=a.camera_offset)
    for s in a.sessions:
        sp = Path(s)
        if not (sp / "frames" / "frames.csv").exists():
            print(f"skip {sp}: no camera frames (LIVE session?)")
            continue
        label_session(sp, backend, cfg, a.every, a.overlays)


if __name__ == "__main__":
    main()
