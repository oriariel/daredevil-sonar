"""Acoustic-inertial state estimation.

LateralEKF
    State ``x = [y, W, psi]``: lateral offset of the phone from the corridor
    centre line (+ toward the left wall), corridor width, heading relative to
    the corridor axis.  Process model driven by the IMU (walking speed from
    step detection, yaw rate from the gyro):  ``y' = y + v sin(psi) dt``,
    ``psi' = psi + omega dt``.  Measurements: left/right wall distances
    ``dL = W/2 - y``, ``dR = W/2 + y`` with per-measurement variance coming from
    the estimator (classical peak strength or the network's predicted
    uncertainty).  Candidates are associated by Mahalanobis gating, so a torso
    echo mislabelled as a wall cannot drag the estimate.

FrontTracker
    Small multi-target tracker for frontal reflectors, state ``[d, w]``: range
    and the target's own radial velocity.  The own-motion closing speed
    ``v cos(psi)`` comes from the IMU, so the predicted range shrinks while
    walking even between acoustic updates.  M-of-N confirmation (2 of 3 frames,
    i.e. 80 ms) for sudden obstacles, deletion after ~200 ms of misses for a
    clean recovery once an obstacle leaves.  A *clutter map* learns broadside
    echoes whose range stays constant while the user walks (floor, ceiling,
    torso, symmetric walls) and forbids starting new tracks there.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import Config


# ============================================================== lateral EKF
@dataclass
class SideCandidate:
    z: float
    sigma: float
    own_side: bool = True         # measured by the emitter facing that wall (alternate mode)


class LateralEKF:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.x = np.zeros(3)
        self.P = np.eye(3)
        self.initialized = False
        self.history = {"left": deque(maxlen=8), "right": deque(maxlen=8)}   # own-side candidate lists
        self.last_update_t = {"left": -1e9, "right": -1e9}
        self.rejects = {"left": 0, "right": 0}
        self.anchored = {"left": False, "right": False}
        self._single_wait = 0
        self.heading_at_init = 0.0
        self.t = 0.0

    def reset(self) -> None:
        self.initialized = False
        self.anchored = {"left": False, "right": False}
        self._single_wait = 0
        self.rejects = {"left": 0, "right": 0}
        self.history = {"left": deque(maxlen=8), "right": deque(maxlen=8)}

    def predict(self, t: float, v: float, yaw_rate: float, heading: float) -> None:
        dt = float(np.clip(t - self.t, 0.0, 0.5))
        self.t = t
        if not self.initialized:
            return
        if abs(heading - self.heading_at_init) > self.cfg.fusion.turn_reset_rad:
            self.reset()                                   # turned into a different corridor
            return
        f = self.cfg.fusion
        y, W, psi = self.x
        self.x = np.array([y + v * np.sin(psi) * dt, W, psi + yaw_rate * dt])
        F = np.array([[1.0, 0.0, v * np.cos(psi) * dt], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        Q = np.diag([f.q_y ** 2 * dt, f.q_w ** 2 * dt, f.q_psi ** 2 * dt])
        self.P = F @ self.P @ F.T + Q
        # keep psi bounded: lateral motion inside a corridor never exceeds ~45 deg
        self.x[2] = float(np.clip(self.x[2], -0.8, 0.8))

    @staticmethod
    def _H(side: str) -> np.ndarray:
        return np.array([-1.0, 0.5, 0.0]) if side == "left" else np.array([1.0, 0.5, 0.0])

    def predicted(self, side: str) -> tuple[float, float]:
        H = self._H(side)
        return float(H @ self.x), float(np.sqrt(max(float(H @ self.P @ H), 0.0)))

    def _set_sides(self, dl: float, dr: float, sl: float, sr: float) -> None:
        """State [y, W] from the two wall distances and their independent uncertainties."""
        T = np.array([[-0.5, 0.5], [1.0, 1.0]])           # (dl, dr) -> (y, W)
        psi = float(self.x[2]) if self.initialized else 0.0
        self.x = np.array([(dr - dl) / 2, dl + dr, psi])
        P = np.zeros((3, 3))
        P[:2, :2] = T @ np.diag([sl ** 2, sr ** 2]) @ T.T
        P[2, 2] = 0.15 ** 2 if not self.initialized else self.P[2, 2]
        self.P = P

    def _is_corner_of(self, z: float, d: float) -> bool:
        g, tol = self.cfg.geometry, self.cfg.classical.corner_tol_m
        return any(abs(z - float(np.hypot(d, h))) <= tol
                   for h in (g.phone_height_m, g.ceiling_height_m - g.phone_height_m) if h > 0.2)

    def _consistent(self, history, tol: float = 0.05, min_frac: float = 0.6, min_frames: int = 4,
                    corner_frac: float = 0.3):
        """Nearest value that reappears (within tol) in >= min_frac of the recent frames.

        A wall's floor/ceiling corner is often steadier than the flat wall itself; if the
        winner is the corner of a nearer value seen in >= corner_frac of the frames, the
        nearer value (the wall) is returned instead.
        """
        if len(history) < min_frames:
            return None
        values = sorted({round(v, 3) for frame in history for v in frame})

        def support(z: float) -> int:
            return sum(any(abs(z - v) <= tol for v in frame) for frame in history)

        for z in sorted(history[-1]):
            if support(z) >= min_frac * len(history):
                for w in values:
                    if w < z - tol and self._is_corner_of(z, w) and support(w) >= corner_frac * len(history):
                        return w
                return z
        return None

    def update(self, t: float, cands: dict[str, list[SideCandidate]], heading: float) -> None:
        f = self.cfg.fusion
        for side in ("left", "right"):
            own = [c.z for c in cands.get(side) or [] if c.own_side]
            if own:
                self.history[side].append(own)
        if not self.initialized:
            zl = self._consistent(self.history["left"])
            zr = self._consistent(self.history["right"])
            if zl is not None and zr is not None:
                self.x = np.array([(zr - zl) / 2, zl + zr, 0.0])
                self.P = np.diag([0.05 ** 2, 0.1 ** 2, 0.15 ** 2])
                self.anchored = {"left": True, "right": True}
                self.last_update_t = {"left": t, "right": t}
            elif zl is not None or zr is not None:
                self._single_wait += 1
                if self._single_wait < 8:               # give the other wall a moment to confirm
                    return
                # one wall only (the other is out of range, open, or not illuminated): start with it
                # and leave the other side unknown until it shows a consistent echo of its own
                side = "left" if zl is not None else "right"
                z = zl if zl is not None else zr
                self._set_sides(z if side == "left" else 1.0, z if side == "right" else 1.0,
                                0.05 if side == "left" else 1.0, 0.05 if side == "right" else 1.0)
                self.anchored = {"left": side == "left", "right": side == "right"}
                self.last_update_t = {"left": t if side == "left" else -1e9, "right": t if side == "right" else -1e9}
            else:
                self._single_wait = 0
                return
            self.initialized = True
            self.heading_at_init = heading
            return
        for side in ("left", "right"):
            lst = cands.get(side) or []
            if not self.anchored[side]:
                z = self._consistent(self.history[side])
                if z is not None:
                    other = "right" if side == "left" else "left"
                    d_other, _ = self.predicted(other)
                    dl, dr = (z, d_other) if side == "left" else (d_other, z)
                    self._set_sides(dl, dr, 0.05, 0.05)
                    self.anchored[side] = True
                    self.last_update_t[side] = t
                continue
            if not lst:
                continue
            H = self._H(side)
            best = None
            for c in lst:
                sig = max(c.sigma, f.meas_sigma_floor_m) * (1.0 if c.own_side else 1.5)
                S = float(H @ self.P @ H) + sig ** 2
                nu = c.z - float(H @ self.x)
                d2 = nu * nu / S
                if best is None or d2 < best[0]:
                    best = (d2, nu, S, sig, c)
            d2, nu, S, sig, c = best
            if d2 <= f.gate_chi2:
                K = self.P @ H / S
                self.x = self.x + K * nu
                I_KH = np.eye(3) - np.outer(K, H)
                self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * sig ** 2      # Joseph form
                self.P = 0.5 * (self.P + self.P.T)
                self.last_update_t[side] = t
                self.rejects[side] = 0
            elif any(c.own_side for c in lst):
                self.rejects[side] += 1
                z = self._consistent(self.history[side]) if self.rejects[side] >= f.reinit_after else None
                d_now = self.predicted(side)[0]
                if z is not None and self._is_corner_of(z, d_now):
                    z = None              # the floor/ceiling corner of the wall we already track
                if z is not None and z > d_now + 0.3:
                    # Jumping OUTWARD to a much farther echo: a near wall that went quiet inside the
                    # hand-echo zone must not be replaced by a far phantom (S26 hand-held, wall at
                    # 0.40 m -> 1.7 m).  Near the hand zone never; elsewhere only on firm evidence.
                    near_hand = d_now < self.cfg.classical.side_min_range_m + 0.15
                    if near_hand or self._consistent(self.history[side], min_frac=0.9, min_frames=8) != z:
                        z = None
                if z is not None:
                    # the wall really moved (alcove, doorway, corridor widened): re-anchor this
                    # side, keep the other wall where it is
                    other = "right" if side == "left" else "left"
                    d_other, _ = self.predicted(other)
                    dl, dr = (z, d_other) if side == "left" else (d_other, z)
                    self.x[0] = (dr - dl) / 2
                    self.x[1] = dl + dr
                    self.P[:2, :2] = np.diag([0.05 ** 2, 0.1 ** 2])
                    self.rejects[side] = 0
                    self.last_update_t[side] = t
        self.x[1] = max(self.x[1], 0.2)
        # the phone is between the walls: both predicted distances stay positive
        half = self.x[1] / 2.0 - 0.05
        self.x[0] = float(np.clip(self.x[0], -half, half))

    def output(self, t: float, stale_s: float = 0.8) -> dict:
        if not self.initialized:
            return {"d_left": None, "d_right": None, "width": None, "sigma_left": None,
                    "sigma_right": None, "lateral": None, "psi": None}
        dl, sl = self.predicted("left")
        dr, sr = self.predicted("right")
        return {"d_left": dl if t - self.last_update_t["left"] < stale_s else None,
                "d_right": dr if t - self.last_update_t["right"] < stale_s else None,
                "sigma_left": sl, "sigma_right": sr,
                "width": float(self.x[1]), "lateral": float(self.x[0]), "psi": float(self.x[2])}


# ============================================================= clutter map
class ClutterMap:
    """Ranges of broadside echoes that stay constant while the user walks."""

    def __init__(self, cfg: Config, bin_m: float = 0.025, max_range: float = 5.0):
        self.cfg = cfg
        self.bin = bin_m
        n = int(max_range / bin_m) + 1
        self.persist = np.zeros(n)                # consecutive walking frames with an echo here
        self.weight = np.zeros(n)                 # learned clutter strength (decays)
        self.permanent = np.zeros(n)              # self-clutter measured at calibration (torso, case)
        g = cfg.geometry
        for r in (g.phone_height_m, g.ceiling_height_m - g.phone_height_m):   # prior: floor & ceiling
            self._mark(r, 1.0)

    def _idx(self, r: float) -> int:
        return int(np.clip(round(r / self.bin), 0, len(self.weight) - 1))

    def add_permanent(self, r: float) -> None:
        k = self._idx(r)
        self.permanent[max(k - 3, 0):k + 4] = 1.0

    def _mark(self, r: float, w: float) -> None:
        k = self._idx(r)
        self.weight[max(k - 2, 0):k + 3] = np.maximum(self.weight[max(k - 2, 0):k + 3], w)

    def update(self, ranges: list[float], speed: float, dt: float) -> None:
        f = self.cfg.fusion
        self.weight *= np.exp(-dt / f.clutter_decay_s)
        g = self.cfg.geometry
        for r in (g.phone_height_m, g.ceiling_height_m - g.phone_height_m):
            self._mark(r, 0.6)
        if speed < f.clutter_learn_speed:
            return                                # standing still: everything is static, learn nothing
        hit = np.zeros_like(self.persist, bool)
        for r in ranges:
            k = self._idx(r)
            hit[max(k - 1, 0):k + 2] = True
        self.persist = np.where(hit, self.persist + 1, 0)
        frames_needed = int(round(1.0 / max(self.cfg.chirp.period_s, 1e-3)))     # ~1 s
        for k in np.nonzero(self.persist >= frames_needed)[0]:
            self.weight[max(k - 2, 0):k + 3] = 1.0

    def is_clutter(self, r: float) -> bool:
        k = self._idx(r)
        sl = slice(max(k - 1, 0), k + 2)
        return bool(max(self.weight[sl].max(), self.permanent[sl].max()) > 0.5)

    def ranges(self) -> list[float]:
        return [float(k * self.bin) for k in np.nonzero(np.maximum(self.weight, self.permanent) > 0.5)[0]]


# ============================================================ front tracker
@dataclass
class FrontCandidate:
    d: float
    sigma: float
    strength: float = 0.0
    trusted: bool = False         # network output: skip the clutter-map test
    raw_d: float | None = None    # measured range before Doppler correction (clutter tests use this)


@dataclass
class Track:
    id: int
    x: np.ndarray                 # [d, w]
    P: np.ndarray
    hits: list = field(default_factory=list)
    misses: int = 0
    confirmed: bool = False
    age: int = 0
    walk_hist: deque = field(default_factory=lambda: deque(maxlen=60))   # (t, d) while walking
    z_max: float = 0.0            # farthest MEASURED range: measured approach > 0.3 m proves a real object
    z_last: float = 0.0           # latest measured range
    off_axis: bool = False

    @property
    def proven(self) -> bool:
        """Watched (by measurements, not prediction) approaching by more than 0.3 m."""
        return self.z_max - self.z_last > 0.3


class FrontTracker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tracks: list[Track] = []
        self.next_id = 1
        self.t = None
        self.clutter = ClutterMap(cfg)

    def doppler_bias(self, closing: float, polarity: int) -> float:
        """LFM range-Doppler coupling: range error of a reflector closing at `closing` m/s.

        Two-way Doppler f_d = 2 v f_c / c shifts the compressed peak by f_d T / B
        seconds, i.e. v f_c T / B metres of one-way range: an up-sweep reads the
        target closer, a down-sweep farther (4.5 cm at 0.8 m/s for 18-21.5 kHz / 10 ms).
        """
        ch = self.cfg.chirp
        fc = 0.5 * (ch.f0_hz + ch.f1_hz)
        delta = closing * fc * ch.duration_s / abs(ch.f1_hz - ch.f0_hz)
        return -delta if polarity == 0 else +delta

    def step(self, t: float, cands: list[FrontCandidate], speed: float, psi: float, polarity: int = 0,
             predicted_clutter: list[float] | None = None) -> dict:
        f = self.cfg.fusion
        dt = 0.04 if self.t is None else float(np.clip(t - self.t, 0.0, 0.5))
        self.t = t
        closing = speed * float(np.cos(psi or 0.0))
        bias = self.doppler_bias(closing, polarity)
        cands = [FrontCandidate(c.d - bias, c.sigma, c.strength, c.trusted, c.d) if not c.trusted
                 else FrontCandidate(c.d, c.sigma, c.strength, True, c.d) for c in cands]
        self.clutter.update([c.raw_d for c in cands if not c.trusted], speed, dt)
        geo_clutter = predicted_clutter or []

        def in_geo(r: float, tol: float = 0.07) -> bool:
            return any(abs(r - g) < tol for g in geo_clutter)

        def in_self(r: float) -> bool:
            k = self.clutter._idx(r)
            return bool(self.clutter.permanent[max(k - 1, 0):k + 2].max() > 0.5)
        # ---- predict
        F = np.array([[1.0, dt], [0.0, f.front_w_decay]])
        Q = np.diag([(0.03 ** 2) * dt + (0.1 * speed * dt) ** 2, f.front_q_w ** 2 * dt])
        for tr in self.tracks:
            tr.x = F @ tr.x + np.array([-closing * dt, 0.0])
            tr.P = F @ tr.P @ F.T + Q
            tr.age += 1
        # ---- associate (greedy, nearest in Mahalanobis distance)
        pairs = []
        for ti, tr in enumerate(self.tracks):
            for ci, c in enumerate(cands):
                S = tr.P[0, 0] + c.sigma ** 2
                nu = c.d - tr.x[0]
                gate = float(np.clip(3 * np.sqrt(S), f.front_gate_m, 0.45))
                range_rate = -closing + float(tr.x[1])
                slow_proven = tr.proven and tr.misses == 0 and abs(range_rate) < 0.45
                if not c.trusted and in_self(c.raw_d) and not slow_proven:
                    # The torso echo sits at a fixed range behind the phone.  Only a track that is
                    # already there, or a real object we have watched approach and that is now
                    # closing slowly (the user is stopping in front of a door) may take it over; a
                    # fast-closing track (walking through a doorway) must not be captured by it.
                    gate = 0.10
                if abs(nu) <= gate:
                    pairs.append((nu * nu / S, ti, ci))
        pairs.sort()
        used_t, used_c = set(), set()
        for _, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            tr, c = self.tracks[ti], cands[ci]
            H = np.array([1.0, 0.0])
            S = float(H @ tr.P @ H) + c.sigma ** 2
            K = tr.P @ H / S
            tr.x = tr.x + K * (c.d - tr.x[0])
            tr.P = (np.eye(2) - np.outer(K, H)) @ tr.P
            tr.hits.append(1)
            tr.misses = 0
            tr.z_max = max(tr.z_max, c.d)
            tr.z_last = c.d
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.hits.append(0)
                tr.misses += 1
            tr.hits = tr.hits[-f.front_confirm_n:]
            if not tr.confirmed and sum(tr.hits) >= f.front_confirm_m:
                tr.confirmed = True
        # ---- births (never inside learned clutter unless the network vouches for it)
        for ci, c in enumerate(cands):
            if ci in used_c:
                continue
            if not c.trusted and (self.clutter.is_clutter(c.raw_d) or in_geo(c.raw_d)):
                continue
            self.tracks.append(Track(self.next_id, np.array([c.d, 0.0]),
                                     np.diag([c.sigma ** 2, 0.5 ** 2]), hits=[1], z_max=c.d, z_last=c.d))
            self.next_id += 1
        # ---- a reflector whose range stays constant while the user walks toward it moves WITH the
        #      user (torso, floor, ceiling, symmetric corridor walls): reclassify as clutter
        for tr in self.tracks:
            if tr.proven:
                tr.walk_hist.clear()
                continue
            if closing >= f.clutter_learn_speed and tr.misses == 0:
                tr.walk_hist.append((t, float(tr.x[0])))
            elif closing < 0.5 * f.clutter_learn_speed:
                tr.walk_hist.clear()
            if len(tr.walk_hist) >= 2:
                (ta, da), (tb, db) = tr.walk_hist[0], tr.walk_hist[-1]
                if tb - ta >= 1.0 and abs(db - da) < 0.3 * closing * (tb - ta):
                    tr.misses = 10 ** 6
                    self.clutter._mark(db, 1.0)
        # ---- tracks that never approached and sit on predicted room / body clutter are clutter
        for tr in self.tracks:
            if not tr.proven and (in_geo(float(tr.x[0])) or in_self(float(tr.x[0]))):
                tr.misses = 10 ** 6
        # ---- deaths
        max_range = self.cfg.classical.front_max_range_m
        def allowed_misses(tr: Track) -> int:
            if not tr.confirmed:
                return 1
            # an object tracked while approaching for >0.3 m is real: coast it twice as long through
            # frames where its echo merges with a side wall or the torso echo
            return 2 * f.front_max_miss if tr.proven else f.front_max_miss
        self.tracks = [tr for tr in self.tracks
                       if tr.misses <= allowed_misses(tr) and 0.15 < tr.x[0] < max_range + 0.3]
        return self.output(closing)

    @staticmethod
    def lateral_offset(tr: Track, closing: float) -> float | None:
        """Bearing from motion: a static reflector at bearing theta closes at v*cos(theta).

        The track's own-velocity state w absorbs the deficit (w = v (1 - cos theta)),
        so the lateral offset d*sin(theta) is observable while walking.  Used to
        drop door-frame and corridor-corner retro-reflections that are not in the path.
        """
        if closing < 0.4 or tr.age < 12 or tr.P[1, 1] > 0.05:
            return None
        cos_t = float(np.clip((closing - tr.x[1]) / closing, 0.0, 1.0))
        return float(tr.x[0] * np.sqrt(max(0.0, 1 - cos_t ** 2)))

    def output(self, closing: float) -> dict:
        f = self.cfg.fusion
        conf = []
        for tr in self.tracks:
            if not tr.confirmed:
                continue
            lat = self.lateral_offset(tr, closing)
            tr.off_axis = lat is not None and lat > 0.5
            # never report a NEAR obstacle from prediction alone: within 1 m require an echo in the
            # last two frames (coasting through a doorway would otherwise invent a phantom wall)
            if tr.x[0] < 1.0 and tr.misses >= 2:
                continue
            if not tr.off_axis:
                conf.append(tr)
        if not conf:
            return {"d_front": None, "sigma_front": None, "front_track": None, "closing_speed": closing,
                    "ttc": None, "alert": False, "tracks": self._dump()}
        tr = min(conf, key=lambda t: t.x[0])
        d = float(tr.x[0])
        rate = closing - float(tr.x[1])          # positive = range shrinking
        ttc = d / rate if rate > 0.1 else None
        alert = d < f.front_alert_m or (ttc is not None and ttc < f.ttc_alert_s)
        return {"d_front": d, "sigma_front": float(np.sqrt(tr.P[0, 0])), "front_track": tr.id,
                "closing_speed": rate, "ttc": ttc, "alert": bool(alert), "tracks": self._dump()}

    def _dump(self) -> list:
        return [{"id": t.id, "d": round(float(t.x[0]), 3), "confirmed": t.confirmed, "misses": t.misses,
                 "off_axis": t.off_axis} for t in self.tracks]


# ================================================================ wall map
class WallMap:
    """2-D map of wall points from dead-reckoned pose + fused wall distances.

    The pose comes from IMU-only pedestrian dead reckoning, so the map drifts
    (no loop closure); it is a visual aid showing the corridor geometry the
    sonar has swept, not a metric SLAM map.
    """

    def __init__(self, max_points: int = 3000, min_move: float = 0.05):
        self.pos = np.zeros(2)
        self.heading = 0.0
        self.trail: list[list[float]] = []
        self.points = {"left": [], "right": [], "front": []}
        self.max_points = max_points
        self.min_move = min_move
        self._last = None
        self.t = None

    def reset(self) -> None:
        self.__init__(self.max_points, self.min_move)

    def step(self, t: float, speed: float, heading: float, d_left, d_right, d_front) -> None:
        dt = 0.0 if self.t is None else float(np.clip(t - self.t, 0.0, 0.5))
        self.t = t
        self.heading = heading
        self.pos = self.pos + speed * dt * np.array([np.cos(heading), np.sin(heading)])
        if self._last is not None and np.linalg.norm(self.pos - self._last) < self.min_move:
            return
        self._last = self.pos.copy()
        self.trail.append(self.pos.round(3).tolist())
        n_left = np.array([-np.sin(heading), np.cos(heading)])
        fwd = np.array([np.cos(heading), np.sin(heading)])
        if d_left is not None:
            self.points["left"].append((self.pos + d_left * n_left).round(3).tolist())
        if d_right is not None:
            self.points["right"].append((self.pos - d_right * n_left).round(3).tolist())
        if d_front is not None:
            self.points["front"].append((self.pos + d_front * fwd).round(3).tolist())
        for k in self.points:
            self.points[k] = self.points[k][-self.max_points:]
        self.trail = self.trail[-self.max_points:]
