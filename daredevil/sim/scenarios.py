"""Walk trajectories, indoor scenes, ground truth and IMU synthesis.

Scenarios mirror the four acceptance tests:

* ``corridor_walk``    Test 1: 12 m corridor walk, centre -> near-left -> centre -> near-right,
                       with MARK events at lane boundaries (as the user would press them).
* ``door_approach``    Test 2a: walk toward a closed door and stop 40 cm in front of it.
* ``doorway_pass``     Test 2b: same approach but the door is open; walk into the next room.
* ``dynamic_obstacle`` Test 3: slow walk, a person steps into the path ~1.5 m ahead, leaves.
* ``board_approach``   Test 3 variant: a flat board is pushed toward the standing user.
* ``calibration``      open area, phone in walking posture (direct-path template capture).
* ``random``           randomised geometry/motion/obstacles for network pre-training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..chirp import DOWN, UP
from ..config import Config
from .acoustics import AcousticRenderer, Cylinder, DeviceModel, Plane, Scene, axis_plane

G = 9.80665


# =============================================================== trajectory
@dataclass
class Trajectory:
    t: np.ndarray                 # [N] seconds (1 kHz grid)
    pos: np.ndarray               # [N, 3] world (x along corridor, y left, z up)
    yaw: np.ndarray               # [N] heading of the phone's forward axis
    speed: np.ndarray             # [N] walking speed
    steps: np.ndarray             # heel-strike times

    def index(self, tq: float) -> int:
        return int(np.clip(np.searchsorted(self.t, tq), 0, len(self.t) - 1))

    def pose(self, tq: float):
        i = self.index(tq)
        return self.pos[i].copy(), float(self.yaw[i])


def rot_body(yaw: float) -> np.ndarray:
    """Columns are the body axes (x fwd, y left, z up) expressed in the world frame."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def build_trajectory(duration: float, speed_fn: Callable[[np.ndarray], np.ndarray],
                     lateral_fn: Callable[[np.ndarray], np.ndarray], x0: float, h: float,
                     rng: np.random.Generator, bounce: float = 0.022, sway: float = 0.012,
                     dt: float = 1e-3) -> Trajectory:
    t = np.arange(0.0, duration, dt)
    v_cmd = speed_fn(t)
    # first-order lag so speed changes are physically smooth (no infinite acceleration)
    v = np.empty_like(v_cmd)
    acc = 0.0
    for i, vc in enumerate(v_cmd):
        acc = acc + (vc - acc) * min(1.0, dt / 0.35)
        v[i] = acc
    s = np.cumsum(v) * dt
    x = x0 + s
    y_lat = lateral_fn(s)
    step_f = np.where(v > 0.12, 1.0 + 0.7 * v, 0.0)
    phase = 2 * np.pi * np.cumsum(step_f) * dt
    walk = np.clip(v / 1.0, 0.0, 1.0)
    z = h + bounce * walk * np.sin(phase)
    y = y_lat + sway * walk * np.sin(0.5 * phase)
    dy = np.gradient(y_lat, dt)
    yaw = np.arctan2(dy, np.maximum(v, 1e-3))
    yaw = np.where(v > 0.05, yaw, 0.0)
    # slow hand yaw wobble (~1 deg)
    yaw = yaw + np.deg2rad(1.0) * np.sin(2 * np.pi * 0.23 * t + rng.uniform(0, 6.28))
    # heel strikes at bounce minima while walking
    k = np.floor((phase - 1.5 * np.pi) / (2 * np.pi))
    strikes = t[1:][(np.diff(k) > 0) & (v[1:] > 0.12)]
    return Trajectory(t, np.stack([x, y, z], 1), yaw, v, strikes)


def speed_profile(segments: list[tuple[float, float]]) -> Callable:
    """Piecewise-constant commanded speed [(until_t, speed), ...]."""
    ends = np.array([a for a, _ in segments])
    vals = np.array([b for _, b in segments])

    def f(t):
        idx = np.clip(np.searchsorted(ends, t, side="right"), 0, len(vals) - 1)
        return vals[idx]
    return f


def lane_profile(points: list[tuple[float, float]], ramp: float = 1.5) -> Callable:
    """Lateral offset vs along-track distance, smooth transitions of length `ramp`."""
    def f(s):
        y = np.full_like(s, points[0][1], dtype=float)
        for (s_a, y_a), (s_b, y_b) in zip(points[:-1], points[1:]):
            y = y + (y_b - y_a) * smoothstep((s - s_b) / ramp + 0.5)
        return y
    return f


# ==================================================================== scenes
@dataclass
class World:
    """Static architecture plus time-varying objects."""
    static: list[Plane]
    dynamic: Callable[[float], tuple[list[Plane], list[Cylinder]]] = lambda t: ([], [])
    corridor_width: float = np.nan
    notes: dict = field(default_factory=dict)

    def scene(self, t: float, pos: np.ndarray, yaw: float, jitter: np.ndarray | None = None,
              torso: bool = True) -> Scene:
        planes = list(self.static)
        dyn_p, dyn_c = self.dynamic(t)
        planes += dyn_p
        if torso:
            planes.append(torso_plane(pos, yaw, jitter))
        return Scene(planes=planes, cylinders=list(dyn_c))


def torso_plane(pos: np.ndarray, yaw: float, jitter: np.ndarray | None, arm: float = 0.42) -> Plane:
    """The user's torso, an arm's length behind the phone (moves with the phone + breathing jitter)."""
    R = rot_body(yaw)
    jitter = np.zeros(3) if jitter is None else jitter
    c = pos - arm * R[:, 0] + np.array([0, 0, -0.05]) + jitter
    return Plane(center=c, normal=R[:, 0].copy(), u=R[:, 1].copy(), v=np.array([0.0, 0.0, 1.0]),
                 hu=0.18, hv=0.28, rho=0.4, kind="torso", second_order=False)


def corridor_world(W: float, H: float, x0: float, x1: float, end: str | None = None,
                   door_w: float = 0.9, door_y: float = 0.0, room_depth: float = 4.5,
                   room_w: float = 4.0, rho_wall: float = 0.9, rho_door: float = 0.85,
                   rho_left: float | None = None, rho_right: float | None = None) -> World:
    """Corridor along +x between x0 and x1; optional end wall at x1 with a door."""
    rl = rho_wall if rho_left is None else rho_left
    rr = rho_wall if rho_right is None else rho_right
    P: list[Plane] = [
        axis_plane("y", +W / 2, -1, (x0, 0.0), (x1, H), rl, "wall_left"),
        axis_plane("y", -W / 2, +1, (x0, 0.0), (x1, H), rr, "wall_right"),
        axis_plane("z", 0.0, +1, (x0, -W / 2), (x1, W / 2), 0.8, "floor"),
        axis_plane("z", H, -1, (x0, -W / 2), (x1, W / 2), 0.8, "ceiling"),
    ]
    if end is None:
        return World(P, corridor_width=W)
    dy0, dy1, dh = door_y - door_w / 2, door_y + door_w / 2, 2.05
    pieces = [((-W / 2, 0.0), (dy0, H)), ((dy1, 0.0), (W / 2, H)), ((dy0, dh), (dy1, H))]
    for lo, hi in pieces:
        if hi[0] - lo[0] > 1e-3:
            P.append(axis_plane("x", x1, -1, lo, hi, rho_wall, "front"))
    if end == "closed":
        P.append(axis_plane("x", x1, -1, (dy0, 0.0), (dy1, dh), rho_door, "door"))
    elif end == "open":
        xr = x1 + room_depth
        P += [axis_plane("x", xr, -1, (-room_w / 2, 0.0), (room_w / 2, H), rho_wall, "front"),
              axis_plane("y", +room_w / 2, -1, (x1, 0.0), (xr, H), rho_wall, "wall_left"),
              axis_plane("y", -room_w / 2, +1, (x1, 0.0), (xr, H), rho_wall, "wall_right"),
              axis_plane("z", 0.0, +1, (x1, -room_w / 2), (xr, room_w / 2), 0.8, "floor"),
              axis_plane("z", H, -1, (x1, -room_w / 2), (xr, room_w / 2), 0.8, "ceiling")]
        for lo, hi in pieces:                       # back side of the wall (seen from the room)
            if hi[0] - lo[0] > 1e-3:
                P.append(axis_plane("x", x1, +1, lo, hi, rho_wall, "back", second_order=False))
    else:
        raise ValueError(end)
    return World(P, corridor_width=W, notes={"end": end, "x_end": x1})


# ============================================================ ground truth
def _ray_plane(o, d, pl: Plane) -> float:
    den = float(np.dot(d, pl.normal))
    if den >= -1e-6:
        return np.inf
    t = float(np.dot(pl.center - o, pl.normal)) / den
    if t <= 0:
        return np.inf
    return t if pl.contains(o + t * d) else np.inf


def _ray_cyl(o, d, cy: Cylinder) -> float:
    oc = np.array([o[0] - cy.x, o[1] - cy.y])
    dd = np.array([d[0], d[1]])
    a = dd @ dd
    if a < 1e-12:
        return np.inf
    b = 2 * oc @ dd
    c = oc @ oc - cy.radius ** 2
    disc = b * b - 4 * a * c
    if disc < 0:
        return np.inf
    t = (-b - np.sqrt(disc)) / (2 * a)
    if t <= 0:
        return np.inf
    z = o[2] + t * d[2]
    return t if cy.z0 <= z <= cy.z1 else np.inf


def ground_truth(scene: Scene, pos: np.ndarray, yaw: float, cfg: Config) -> dict:
    """Perpendicular side-wall distances and frontal clearance from the phone centre."""
    gt = {"d_left": np.nan, "d_right": np.nan, "d_front": np.inf}
    for pl in scene.planes:
        if pl.kind in ("wall_left", "wall_right"):
            along = pos - pl.center
            if abs(np.dot(along, pl.u)) > pl.hu or abs(np.dot(along, pl.v)) > pl.hv:
                continue
            d = float(np.dot(pos - pl.center, pl.normal))         # perpendicular, positive on the free side
            if d <= 0:
                continue
            key = "d_left" if pl.kind == "wall_left" else "d_right"
            if not np.isfinite(gt[key]) or d < gt[key]:
                gt[key] = d
    R = rot_body(yaw)
    fwd = R[:, 0]
    best = np.inf
    for dy in (-0.2, -0.1, 0.0, 0.1, 0.2):
        for dz in (0.0, -0.3):
            o = pos + dy * R[:, 1] + np.array([0, 0, dz])
            for pl in scene.planes:
                if pl.kind in ("floor", "ceiling", "torso"):
                    continue
                if abs(np.dot(pl.normal, fwd)) < 0.5:     # grazing surfaces are acoustically invisible
                    continue
                best = min(best, _ray_plane(o, fwd, pl))
            for cy in scene.cylinders:
                best = min(best, _ray_cyl(o, fwd, cy))
    gt["d_front"] = best
    c = cfg.classical
    gt["left_present"] = bool(np.isfinite(gt["d_left"]) and gt["d_left"] <= c.side_max_range_m)
    gt["right_present"] = bool(np.isfinite(gt["d_right"]) and gt["d_right"] <= c.side_max_range_m)
    gt["front_present"] = bool(np.isfinite(best) and best <= c.front_max_range_m)
    return gt


# =================================================================== IMU
def synth_imu(traj: Trajectory, rng: np.random.Generator, rate: float = 200.0,
              top_left: bool = True) -> dict:
    """Accelerometer (incl. gravity) + gyroscope in Android device axes."""
    dt = traj.t[1] - traj.t[0]
    vel = np.gradient(traj.pos, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    yaw_rate = np.gradient(np.unwrap(traj.yaw), dt)
    ts = np.arange(traj.t[0], traj.t[-1], 1.0 / rate)
    idx = np.clip(np.searchsorted(traj.t, ts), 0, len(traj.t) - 1)
    accel = np.zeros((len(ts), 3))
    gyro = np.zeros((len(ts), 3))
    tremor = np.deg2rad(1.2)
    pitch = tremor * np.sin(2 * np.pi * 0.7 * ts + 0.3)
    roll = tremor * np.sin(2 * np.pi * 0.9 * ts + 1.1)
    b_acc = rng.normal(0, 0.04, 3)
    b_gyr = rng.normal(0, 0.004, 3)
    for k, i in enumerate(idx):
        R = rot_body(traj.yaw[i])
        f_w = acc[i] + np.array([0.0, 0.0, G])
        f_b = R.T @ f_w
        # small hand tilt: rotate body vector by pitch (about y) and roll (about x)
        cp, sp, cr, sr = np.cos(pitch[k]), np.sin(pitch[k]), np.cos(roll[k]), np.sin(roll[k])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        f_b = (Rx @ Ry).T @ f_b
        w_b = (Rx @ Ry).T @ np.array([0.0, 0.0, yaw_rate[i]])
        # body (x fwd, y left, z up) -> Android device axes, top edge to the user's left:
        #   x_dev = +z_body, y_dev = +y_body, z_dev = -x_body
        sgn = 1.0 if top_left else -1.0
        accel[k] = [sgn * f_b[2], sgn * f_b[1], -f_b[0]]
        gyro[k] = [sgn * w_b[2], sgn * w_b[1], -w_b[0]]
    accel += b_acc + rng.normal(0, 0.03, accel.shape)
    gyro += b_gyr + rng.normal(0, 0.003, gyro.shape)
    return {"t": ts, "accel": accel.astype(np.float32), "gyro": gyro.astype(np.float32)}


# ================================================================ sessions
@dataclass
class SimSession:
    name: str
    cfg: Config
    audio: np.ndarray             # int16 [N, 2]  (recorded channel order: ch0 top/left end)
    imu: dict
    gt: list[dict]                # one per emitted chirp
    t_play0: float
    events: list[tuple[float, int, int]]      # (t, code, value)
    boot_offset_ns: int = 5_000_000_000
    meta: dict = field(default_factory=dict)

    def phone_ns(self, t: float) -> int:
        return int(round(t * 1e9)) + self.boot_offset_ns


@dataclass
class ScenarioSpec:
    name: str
    world: World
    traj: Trajectory
    events: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def make_scenario(name: str, cfg: Config, seed: int = 0) -> ScenarioSpec:
    rng = np.random.default_rng(seed)
    h = cfg.geometry.phone_height_m
    H = cfg.geometry.ceiling_height_m
    if name == "corridor_walk":
        W = 1.8
        lanes = [(0.0, 0.0), (3.0, +0.45), (6.0, 0.0), (9.0, -0.45)]
        traj = build_trajectory(14.0, speed_profile([(1.0, 0.0), (13.0, 1.0), (99, 0.0)]),
                                lane_profile(lanes, ramp=1.2), x0=1.0, h=h, rng=rng)
        world = corridor_world(W, H, -3.0, 16.0)
        # MARK presses when the user steps on the floor tape marks (lane hold segments)
        marks = []
        for s_mark in (2.2, 3.8, 5.2, 6.8, 8.2, 9.8, 11.0):
            i = int(np.searchsorted(np.cumsum(traj.speed) * 1e-3, s_mark))
            marks.append((float(traj.t[min(i, len(traj.t) - 1)]), 1, len(marks) + 1))
        # lane holds: left lane between MARK 2 and 3, centre 4-5, right lane 6-7 (tape marks on the floor)
        meta = {"corridor_width": W, "lanes": lanes,
                "segments": [{"from_mark": 2, "to_mark": 3, "d_left": round(W / 2 - 0.45, 3)},
                             {"from_mark": 4, "to_mark": 5, "d_left": round(W / 2, 3)},
                             {"from_mark": 6, "to_mark": 7, "d_left": round(W / 2 + 0.45, 3)}]}
        return ScenarioSpec(name, world, traj, marks, meta)
    if name in ("door_approach", "doorway_pass"):
        W, x_end = 2.0, 6.0
        if name == "door_approach":
            stop_x = x_end - 0.40
            dist = stop_x - 1.5
            walk_t = dist / 0.8
            traj = build_trajectory(walk_t + 6.0, speed_profile([(1.0, 0.0), (1.0 + walk_t - 0.25, 0.8), (99, 0.0)]),
                                    lambda s: 0.0 * s, x0=1.5, h=h, rng=rng)
            # rescale so the phone stops exactly 0.40 m from the door
            traj.pos[:, 0] = 1.5 + (traj.pos[:, 0] - 1.5) * dist / max(traj.pos[-1, 0] - 1.5, 1e-6)
            world = corridor_world(W, H, -3.0, x_end, end="closed")
            meta = {"stop_distance": 0.40, "x_end": x_end}
        else:
            traj = build_trajectory(12.0, speed_profile([(1.0, 0.0), (11.0, 0.8), (99, 0.0)]),
                                    lambda s: 0.0 * s, x0=1.5, h=h, rng=rng)
            world = corridor_world(W, H, -3.0, x_end, end="open", room_depth=4.5, room_w=4.0)
            meta = {"x_end": x_end}
        return ScenarioSpec(name, world, traj, [], meta)
    if name == "dynamic_obstacle":
        W = 2.2
        # walk slowly, stop when the person steps in, resume when they leave
        traj = build_trajectory(16.0, speed_profile([(1.0, 0.0), (5.6, 0.6), (9.4, 0.0), (15.0, 0.6), (99, 0.0)]),
                                lambda s: 0.0 * s, x0=0.0, h=h, rng=rng)
        t_in, t_out = 5.0, 8.6
        x_person = float(traj.pose(t_in)[0][0] + 1.5)

        def dyn(t):
            if t < t_in - 0.6 or t > t_out + 0.6:
                return [], []
            if t < t_in:
                y = -1.0 + (1.0 * smoothstep((t - (t_in - 0.6)) / 0.6))
            elif t <= t_out:
                y = 0.0
            else:
                y = 1.0 * smoothstep((t - t_out) / 0.6)
            return [], [Cylinder(x_person, y, 0.18, 0.0, 1.75, sigma=0.12)]
        world = corridor_world(W, H, -3.0, 30.0)
        world.dynamic = dyn
        return ScenarioSpec(name, world, traj, [(t_in, 4, 3)], {"t_in": t_in, "t_out": t_out,
                                                              "x_person": x_person})
    if name == "board_approach":
        W = 2.2
        traj = build_trajectory(10.0, speed_profile([(99, 0.0)]), lambda s: 0.0 * s, x0=0.0, h=h, rng=rng)

        def dyn(t):
            if t < 2.0 or t > 8.0:
                return [], []
            x = 2.5 - 0.5 * (min(t, 5.0) - 2.0) if t <= 6.0 else 2.5      # approach to 1.0 m, then leave
            if t > 6.0:
                return [], []
            return [axis_plane("x", x, -1, (-0.3, h - 0.45), (0.3, h + 0.45), 0.9, "board",
                               second_order=False)], []
        world = corridor_world(W, H, -3.0, 30.0)
        world.dynamic = dyn
        return ScenarioSpec(name, world, traj, [], {})
    if name == "calibration":
        traj = build_trajectory(5.0, speed_profile([(99, 0.0)]), lambda s: 0.0 * s, x0=0.0, h=h, rng=rng)
        world = World([axis_plane("z", 0.0, +1, (-50, -50), (50, 50), 0.8, "floor")])
        return ScenarioSpec(name, world, traj, [], {})
    if name == "random":
        return random_scenario(cfg, rng)
    raise ValueError(f"unknown scenario {name}")


def random_scenario(cfg: Config, rng: np.random.Generator) -> ScenarioSpec:
    h = rng.uniform(1.05, 1.45)
    H = rng.uniform(2.4, 3.2)
    W = rng.uniform(1.2, 3.0)
    dur = rng.uniform(10, 16)
    v = rng.uniform(0.4, 1.3)
    n_lanes = rng.integers(2, 5)
    span = W / 2 - 0.35
    lanes = [(0.0, rng.uniform(-span, span))]
    for k in range(1, n_lanes):
        lanes.append((k * dur * v / n_lanes, rng.uniform(-span, span)))
    stops = sorted(rng.uniform(1.0, dur - 1, 2))
    segs = [(1.0, 0.0), (stops[0], v), (stops[0] + rng.uniform(0, 2), 0.0), (99, v * rng.uniform(0.6, 1.0))]
    traj = build_trajectory(dur, speed_profile(segs), lane_profile(lanes, ramp=rng.uniform(1.0, 2.5)),
                            x0=0.0, h=h, rng=rng)
    x_reach = traj.pos[-1, 0]
    end = rng.choice([None, "closed", "open"], p=[0.4, 0.35, 0.25])
    x_end = x_reach + rng.uniform(0.35, 3.0) if end is not None else x_reach + 20
    soft = rng.random() < 0.2
    world = corridor_world(W, H, -3.0, x_end, end=end, door_y=rng.uniform(-0.3, 0.3) * W / 2,
                           rho_wall=rng.uniform(0.75, 0.95),
                           rho_left=0.3 if soft and rng.random() < 0.5 else None,
                           rho_right=0.3 if soft and rng.random() >= 0.5 else None)
    if rng.random() < 0.5:
        t_in = rng.uniform(2.0, dur - 3.0)
        t_out = t_in + rng.uniform(1.0, 3.0)
        xp = float(traj.pose(t_in)[0][0] + rng.uniform(0.8, 2.5))
        yp = float(traj.pose(t_in)[0][1] + rng.uniform(-0.25, 0.25))

        def dyn(t, t_in=t_in, t_out=t_out, xp=xp, yp=yp):
            if t_in <= t <= t_out:
                return [], [Cylinder(xp, yp, 0.18, 0.0, 1.75, 0.12)]
            return [], []
        world.dynamic = dyn
    return ScenarioSpec("random", world, traj, [], {"W": W, "end": end})


def render_session(spec: ScenarioSpec, cfg: Config, seed: int = 0, device: DeviceModel | None = None,
                   t_play0: float = 0.1234, noise_scale: float = 1.0) -> SimSession:
    rng = np.random.default_rng(seed + 1000)
    dev = device or DeviceModel.from_config(cfg)
    ren = AcousticRenderer(cfg, dev, rng)
    fs = cfg.audio.sample_rate
    period = cfg.chirp.period_s
    dur = float(spec.traj.t[-1])
    n = int(dur * fs)
    out = np.zeros((n, 2))
    gt = []
    k = 0
    while True:
        te = t_play0 + k * period
        if te + period > dur:
            break
        pos, yaw = spec.traj.pose(te)
        jit = rng.normal(0, 0.004, 3)
        scene = spec.world.scene(te, pos, yaw, jit)
        pos2, yaw2 = spec.traj.pose(te + 1e-3)
        scene2 = spec.world.scene(te + 1e-3, pos2, yaw2, jit)   # same jitter: torso moves with the phone
        paths = ren.paths(scene, pos, rot_body(yaw), scene2, pos2, rot_body(yaw2), dt=1e-3)
        pol = UP if (k % 2 == 0 or cfg.chirp.pattern != "updown") else DOWN
        ren.render_chirp(out, te, pol, paths, t_axis0=0.0)
        g = ground_truth(scene, pos, yaw, cfg)
        g.update({"t": te, "k": k, "polarity": pol, "x": pos[0], "y": pos[1], "yaw": yaw,
                  "speed": float(spec.traj.speed[spec.traj.index(te)]),
                  "corridor_width": spec.world.corridor_width})
        gt.append(g)
        k += 1
    # ------------------------------------------------------------ noise
    out += noise_scale * dev.noise_rms * rng.standard_normal(out.shape)
    # low-frequency ambient (HVAC/voices) - removed by the 15 kHz high-pass
    lf = np.cumsum(rng.standard_normal(n)) * 2e-5
    lf -= np.convolve(lf, np.ones(2001) / 2001, mode="same")
    out += noise_scale * lf[:, None]
    for ts in spec.traj.steps:           # footsteps: broadband impulses with ultrasonic content
        i0 = int(ts * fs)
        L = int(0.012 * fs)
        if i0 + L >= n:
            continue
        burst = np.diff(rng.standard_normal(L + 1)) * np.exp(-np.arange(L) / (0.003 * fs))
        out[i0:i0 + L] += noise_scale * rng.uniform(0.001, 0.004) * burst[:, None] * rng.uniform(0.7, 1.0, 2)
    walking = np.interp(np.arange(n) / fs, spec.traj.t, (spec.traj.speed > 0.15).astype(float))
    rustle = np.diff(rng.standard_normal(n + 1)) * 1.5e-4 * walking
    out += noise_scale * (rustle[:, None] * rng.uniform(0.5, 1.0, 2))
    audio = (np.clip(out, -1.0, 32767 / 32768) * 32768).astype(np.int16)
    imu = synth_imu(spec.traj, rng)
    return SimSession(spec.name, cfg, audio, imu, gt, t_play0, list(spec.events), meta=dict(spec.meta))
