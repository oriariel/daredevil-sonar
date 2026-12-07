"""Pseudo-label geometry on synthetic depth maps rendered from a known corridor."""
import numpy as np
import pytest

from training.geometry_from_depth import (LabelConfig, backproject, labels_from_depth, rotate_k90, up_in_camera,
                                          upright_turns)


def render_corridor(dl, dr, h, H=2.6, front=None, pitch=0.05, roll=-0.03, yaw=0.08, w=240, hgt=180, hfov=70,
                    door=None):
    """Depth map of a corridor seen by a camera at height h (planes: walls, floor, ceiling, optional front wall)."""
    fx = (w / 2) / np.tan(np.radians(hfov / 2))
    K = (fx, fx, (w - 1) / 2, (hgt - 1) / 2)
    v, u = np.mgrid[0:hgt, 0:w]
    rays_c = np.stack([(u - K[2]) / fx, (v - K[3]) / fx, np.ones_like(u, float)], -1)   # camera: x right, y down, z fwd
    # camera -> level world (X fwd, Y left, Z up): base mapping then tilt
    base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)      # cam x->-Y, y->-Z, z->X
    cp, sp, cr, sr, cyw, syw = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll), np.cos(yaw), np.sin(yaw)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Rz = np.array([[cyw, -syw, 0], [syw, cyw, 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx @ base
    d = rays_c @ R.T
    t = np.full(d.shape[:2], np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for axis, val in ((1, dl), (1, -dr), (2, -h), (2, H - h)):
            tt = val / d[..., axis]
            t = np.where((tt > 0) & (tt < t), tt, t)
        if front is not None:
            tt = front / d[..., 0]
            hit = tt > 0
            if door is not None:              # open doorway: hole in the front wall
                y = tt * d[..., 1]
                z = tt * d[..., 2] + h
                hit &= ~((np.abs(y) < door / 2) & (z < 2.05))
            t = np.where(hit & (tt < t), tt, t)
    depth = t * rays_c[..., 2]                # z-depth = t * (camera z component of the ray, which is 1)
    up_cam = np.linalg.inv(R) @ np.array([0, 0, 1.0])
    return depth, K, up_cam


@pytest.mark.parametrize("dl,dr", [(0.45, 1.35), (0.9, 0.9), (1.3, 0.5)])
def test_wall_distances(dl, dr):
    depth, K, up = render_corridor(dl, dr, 1.25)
    cfg = LabelConfig(phone_height_m=1.25, camera_offset_m=0.0)
    lab = labels_from_depth(depth, K, up, top_is_left=True, cfg=cfg)
    assert lab.left_valid and lab.right_valid and lab.floor_ok
    assert abs(lab.d_left - dl) < 0.02 and abs(lab.d_right - dr) < 0.02
    assert lab.front_valid and not lab.front_present        # long empty corridor


def test_scale_correction_and_camera_offset():
    depth, K, up = render_corridor(0.6, 1.2, 1.25)
    cfg = LabelConfig(phone_height_m=1.25, camera_offset_m=0.05)
    lab = labels_from_depth(depth * 1.12, K, up, top_is_left=True, cfg=cfg)   # metric depth 12 % too far
    assert abs(lab.scale - 1 / 1.12) < 0.01
    # camera is 5 cm toward the top edge = left of the phone centre when the top is on the left
    assert abs(lab.d_left - (0.6 + 0.05)) < 0.02 and abs(lab.d_right - (1.2 - 0.05)) < 0.02


def test_front_closed_and_doorway():
    depth, K, up = render_corridor(1.0, 1.0, 1.25, front=1.5, yaw=0.0)
    lab = labels_from_depth(depth, K, up, True, LabelConfig(camera_offset_m=0.0))
    assert lab.front_valid and lab.front_present and abs(lab.d_front - 1.5) < 0.05
    depth, K, up = render_corridor(1.0, 1.0, 1.25, front=1.5, yaw=0.0, door=0.9)
    lab = labels_from_depth(depth, K, up, True, LabelConfig(camera_offset_m=0.0))
    assert not (lab.front_present and lab.d_front < 1.6)      # open doorway: the path is clear


def test_rotation_helpers():
    depth, K, up = render_corridor(0.7, 1.1, 1.25, w=200, hgt=150)
    P0 = backproject(depth, *K)
    for k in range(4):
        d2, K2 = rotate_k90(depth, K, k)
        P2 = backproject(d2, *K2)
        # same 3-D points up to the in-plane rotation of the camera frame
        assert np.allclose(np.sort(P0[:, 2]), np.sort(P2[:, 2]))
        assert np.allclose(np.sort(np.hypot(P0[:, 0], P0[:, 1])), np.sort(np.hypot(P2[:, 0], P2[:, 1])), atol=1e-6)
    # phone in landscape, top edge to the left: device x points up -> natural image is rotated
    up_cam = up_in_camera(np.array([1.0, 0.0, 0.0]))
    assert np.allclose(up_cam, [1, 0, 0])
    k = upright_turns(up_cam)
    vec = np.array([up_cam[0], up_cam[1]])
    for _ in range(k):                         # clockwise quarter turn of an image vector (y down)
        vec = np.array([-vec[1], vec[0]])
    assert np.allclose(vec, [0, -1])
