"""Metric depth map + gravity  ->  pseudo-ground-truth wall distances and frontal clearance.

Used ONLY offline on COLLECT-mode recordings (camera uncovered during the
operator's own data-collection walks).  Pure numpy so it can be unit-tested
without a depth network.

Pipeline per camera frame
1. Back-project the depth map with the camera intrinsics (camera frame: x right,
   y down, z forward).
2. Level it with the accelerometer's gravity direction (phone tilt while walking
   is a few degrees and changes every step - ignoring it biases wall distances).
3. Fix the monocular metric-scale error: fit the floor plane and rescale the
   whole cloud so the camera height equals the tape-measured phone height.
   (Metric monocular depth is typically off by 5-15 % indoors; this is the
   largest single error source in the pseudo-labels.)
4. Side walls: points at roughly phone height, 0.6-4 m ahead, split left/right,
   RANSAC line fit in the top view.  The perpendicular origin->line distance
   is the wall distance and is independent of the heading, exactly like the
   tape-measure ground truth.  Shifted from the camera to the phone centre.
5. Front: points inside the walking tube (|lateral| < tube half-width, above
   the floor, below head height); the 5th-percentile forward distance is the
   frontal clearance, or "absent" if the tube is visibly free up to max range.
Every target carries a validity flag; ambiguous frames are masked out of the
loss instead of producing wrong labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LabelConfig:
    phone_height_m: float = 1.25
    camera_offset_m: float = 0.05        # camera position along the long axis, + toward the TOP edge (measure it)
    side_max_m: float = 3.0
    front_max_m: float = 3.8
    tube_half_width_m: float = 0.30
    slab_low_m: float = -0.45            # height window (relative to the camera) used for walls
    slab_high_m: float = 0.45
    wall_fwd_min_m: float = 0.6
    wall_fwd_max_m: float = 4.0
    min_wall_points: int = 150
    ransac_iters: int = 200
    inlier_tol_m: float = 0.04
    max_wall_angle_deg: float = 35.0
    scale_clip: tuple = (0.75, 1.35)
    stride: int = 4                      # subsample pixels for speed


@dataclass
class FrameLabels:
    d_left: float = np.nan
    d_right: float = np.nan
    d_front: float = np.nan
    left_valid: bool = False
    right_valid: bool = False
    front_valid: bool = False
    left_present: bool = False
    right_present: bool = False
    front_present: bool = False
    scale: float = 1.0
    floor_ok: bool = False
    notes: str = ""


def backproject(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float, stride: int = 1) -> np.ndarray:
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    ok = np.isfinite(z) & (z > 0.05)
    x = (u[ok] - cx) / fx * z[ok]
    y = (v[ok] - cy) / fy * z[ok]
    return np.stack([x, y, z[ok]], 1)


def level_frame(up_cam: np.ndarray) -> np.ndarray:
    """Rows = [forward, left, up] unit vectors expressed in camera coordinates."""
    up = up_cam / np.linalg.norm(up_cam)
    fwd = np.array([0.0, 0.0, 1.0]) - up * up[2]          # optical axis projected on the horizontal
    fwd /= np.linalg.norm(fwd)
    left = np.cross(up, fwd)
    return np.stack([fwd, left, up])


def _ransac_plane_height(h: np.ndarray, rng, tol=0.03, iters=100):
    """Floor height along 'up' (points already levelled: the floor is h = const)."""
    best, best_n = None, 0
    for _ in range(iters):
        c = h[rng.integers(len(h))]
        n = int(np.sum(np.abs(h - c) < tol))
        if n > best_n:
            best, best_n = c, n
    if best is None:
        return None, 0
    inl = np.abs(h - best) < tol
    return float(np.median(h[inl])), int(inl.sum())


def _ransac_line(fwd: np.ndarray, lat: np.ndarray, cfg: LabelConfig, rng):
    """Fit lat = a + b*fwd; returns (perp. distance to origin, inliers, residual std) or None."""
    n = len(fwd)
    if n < cfg.min_wall_points:
        return None
    tan_max = np.tan(np.deg2rad(cfg.max_wall_angle_deg))
    best = None
    for _ in range(cfg.ransac_iters):
        i, j = rng.integers(n, size=2)
        if abs(fwd[i] - fwd[j]) < 0.3:
            continue
        b = (lat[j] - lat[i]) / (fwd[j] - fwd[i])
        if abs(b) > tan_max:
            continue
        a = lat[i] - b * fwd[i]
        res = np.abs(lat - (a + b * fwd)) / np.sqrt(1 + b * b)
        inl = res < cfg.inlier_tol_m
        if best is None or inl.sum() > best[2].sum():
            best = (a, b, inl)
    if best is None or best[2].sum() < cfg.min_wall_points:
        return None
    inl = best[2]
    A = np.stack([np.ones(inl.sum()), fwd[inl]], 1)
    a, b = np.linalg.lstsq(A, lat[inl], rcond=None)[0]               # refine on inliers
    res = lat[inl] - (a + b * fwd[inl])
    return abs(a) / np.sqrt(1 + b * b), int(inl.sum()), float(np.std(res)), (float(a), float(b))


def labels_from_depth(depth: np.ndarray, K: tuple, up_cam: np.ndarray, top_is_left: bool,
                      cfg: LabelConfig = LabelConfig(), seed: int = 0) -> FrameLabels:
    rng = np.random.default_rng(seed)
    fx, fy, cx, cy = K
    P = backproject(depth, fx, fy, cx, cy, cfg.stride)
    out = FrameLabels()
    if len(P) < 500:
        out.notes = "too few depth points"
        return out
    L = level_frame(up_cam) @ P.T                     # [3, N]: forward, left, up
    fwd, lat, up = L
    # ---- 3. metric scale from the floor
    floor_c = up < -0.5 * cfg.phone_height_m
    if floor_c.sum() > 300:
        hf, n = _ransac_plane_height(up[floor_c], rng)
        if hf is not None and n > 200:
            s = cfg.phone_height_m / -hf
            if cfg.scale_clip[0] <= s <= cfg.scale_clip[1]:
                out.scale = float(s)
                out.floor_ok = True
            else:
                out.notes += f"floor scale {s:.2f} rejected; "
    fwd, lat, up = fwd * out.scale, lat * out.scale, up * out.scale
    # ---- 4. side walls
    slab = (up > cfg.slab_low_m) & (up < cfg.slab_high_m) & (fwd > cfg.wall_fwd_min_m) & (fwd < cfg.wall_fwd_max_m)
    # camera -> phone centre: camera sits camera_offset_m toward the top edge
    cam_lat = cfg.camera_offset_m if top_is_left else -cfg.camera_offset_m
    wall_lines = []
    for side, sign in (("left", 1.0), ("right", -1.0)):
        sel = slab & (sign * lat > cfg.tube_half_width_m * 0.5)
        fit = _ransac_line(fwd[sel], sign * lat[sel], cfg, rng)
        if fit is None:
            # no wall visible on that side: absent only if that side's space is visibly free
            free = np.sum(slab & (sign * lat > 0.2) & (sign * lat < cfg.side_max_m))
            setattr(out, f"{side}_valid", bool(free < 30 and np.sum(slab) > 2000))
            continue
        d_cam, n_inl, std, (a, b) = fit
        wall_lines.append((sign, a, b))
        d = d_cam + sign * cam_lat                    # from the phone centre
        ok = std < 0.05 and d > 0.15
        setattr(out, f"d_{side}", float(d))
        setattr(out, f"{side}_valid", bool(ok))
        setattr(out, f"{side}_present", bool(ok and d <= cfg.side_max_m))
    # ---- 5. front clearance in the walking tube
    tube = (np.abs(lat - cam_lat) < cfg.tube_half_width_m) & (up > -cfg.phone_height_m + 0.15) & (up < 0.6) & (fwd > 0.1)
    # side-wall surface grazed by the tube is not a frontal obstacle (it is acoustically invisible
    # at grazing incidence, and the simulator's ground truth defines "front" the same way)
    for sign, a, b in wall_lines:
        tube &= np.abs(sign * lat - (a + b * fwd)) > 2 * cfg.inlier_tol_m
    n_tube = int(tube.sum())
    if n_tube >= 50:
        d = float(np.percentile(fwd[tube], 5))
        out.d_front = d
        out.front_present = d <= cfg.front_max_m
        out.front_valid = True
    else:
        # Free path?  Look at the camera rays that cross the walking tube at max range: if the
        # depth along all of them is beyond max range (or unbounded), nothing is in the way.
        h_, w_ = depth.shape
        v, u = np.mgrid[0:h_:cfg.stride, 0:w_:cfg.stride]
        rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1).reshape(-1, 3)
        Lr = rays @ level_frame(up_cam).T                     # forward, left, up per unit-z ray
        rf = np.maximum(Lr[:, 0], 1e-6)
        r = cfg.front_max_m
        in_tube = ((np.abs(Lr[:, 1] / rf * r - cam_lat) < cfg.tube_half_width_m)
                   & (Lr[:, 2] / rf * r > -cfg.phone_height_m + 0.15) & (Lr[:, 2] / rf * r < 0.6))
        z = depth[::cfg.stride, ::cfg.stride].reshape(-1)[in_tube] * out.scale
        far = ~np.isfinite(z) | (z * rf[in_tube] > r)
        zf = np.where(np.isfinite(z), z, 0.0)
        pf, pl = Lr[in_tube, 0] * zf, Lr[in_tube, 1] * zf
        for sign, a, b in wall_lines:                       # grazed side wall counts as free path
            far |= np.isfinite(z) & (np.abs(sign * pl - (a + b * pf)) <= 2 * cfg.inlier_tol_m)
        out.front_valid = bool(in_tube.sum() >= 20 and far.mean() > 0.95)
        out.front_present = False
        out.notes += "tube free; " if out.front_valid else "tube not visible; "
    return out


# ------------------------------------------------- image rotation / intrinsics
def rotate_k90(img: np.ndarray, K: tuple, k: int) -> tuple[np.ndarray, tuple]:
    """Rotate an image clockwise by k*90 deg and transform pinhole intrinsics accordingly."""
    fx, fy, cx, cy = K
    h, w = img.shape[:2]
    k %= 4
    out = np.rot90(img, -k, axes=(0, 1))
    if k == 0:
        return out, K
    if k == 1:            # (u, v) -> (h-1-v, u)
        return out, (fy, fx, h - 1 - cy, cx)
    if k == 2:            # (u, v) -> (w-1-u, h-1-v)
        return out, (fx, fy, w - 1 - cx, h - 1 - cy)
    return out, (fy, fx, cy, w - 1 - cx)          # k == 3: (u, v) -> (v, w-1-u)


def up_in_camera(up_device: np.ndarray) -> np.ndarray:
    """Gravity 'up' from Android device axes to the camera frame of a natural-orientation image.

    With ImageAnalysis.targetRotation = ROTATION_0, rotating the buffer clockwise
    by rotationDegrees yields the image in the device's natural (portrait)
    orientation: image x = device +x, image y (down) = device -y, and the rear
    camera looks along device -z.
    """
    u = np.asarray(up_device, float)
    return np.array([u[0], -u[1], -u[2]])


def upright_turns(up_cam: np.ndarray) -> int:
    """Clockwise quarter turns that make gravity point down in the image (for the depth network)."""
    # angle (clockwise, image y points down) from the image's "up" (0, -1) to gravity-up's projection;
    # rotating the image clockwise by k*90 deg must bring that projection back to (0, -1)
    ang = np.degrees(np.arctan2(up_cam[0], -up_cam[1]))
    return int(np.round(-ang / 90.0)) % 4
