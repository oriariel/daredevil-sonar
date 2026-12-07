"""6-axis IMU processing: gravity/orientation, heading rate, steps, walking speed, PDR.

Why not integrate the accelerometer for velocity?  A phone MEMS accelerometer
double-integrated drifts by metres within seconds.  Pedestrian dead reckoning
(step detection + Weinberg step length + gyro heading) gives a bounded-error
speed that is good enough to (a) predict how fast a frontal obstacle range
should shrink, (b) tell static clutter (floor/ceiling/torso -- constant range
while walking) from real obstacles, and (c) place wall points on a 2-D map.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from .config import Config
from .geometry import top_end_is_left
from .protocol import SensorType


@dataclass
class ImuState:
    t_ns: int = 0
    g_dev: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))  # unit "up" in device axes
    landscape: bool = False
    top_left: bool | None = None
    speed: float = 0.0
    yaw_rate: float = 0.0            # rad/s about the vertical (+ = turning left)
    heading: float = 0.0             # integrated yaw (rad)
    pos_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    step_count: int = 0
    acc_energy: float = 0.0          # std of vertical acceleration over ~1 s (handling/walking vigour)
    stationary: bool = True
    samples: int = 0

    def features(self) -> np.ndarray:
        """Fixed-length IMU feature vector for the network (8 values)."""
        return np.array([self.g_dev[0], self.g_dev[1], self.g_dev[2], self.speed, self.yaw_rate,
                         self.acc_energy, float(self.stationary), float(self.landscape)], np.float32)


IMU_FEATURES = 8


class ImuProcessor:
    def __init__(self, cfg: Config, rate_hz: float = 200.0):
        self.cfg = cfg
        c = cfg.imu
        self.g = c.gravity
        self.state = ImuState()
        self.sos = butter(2, [0.8, 3.5], btype="bandpass", fs=rate_hz, output="sos")
        self.zi = None
        self._last_acc_t: int | None = None
        self._last_gyr_t: int | None = None
        self._gyro = np.zeros(3)
        self._gbias = np.zeros(3)
        self._f_hist: list[float] = []
        self._f_prev = [0.0, 0.0]
        self._t_prev = 0
        self._last_step_ns: int | None = None
        self._a_min_since = np.inf
        self._av_window: list[float] = []
        self._still_since: int | None = None
        self._g_init = False

    # --------------------------------------------------------------- updates
    def push(self, sensor: int, t_ns: int, xyz: np.ndarray) -> None:
        v = np.asarray(xyz, float)
        if sensor == SensorType.GYRO:
            self._on_gyro(t_ns, v)
        elif sensor == SensorType.ACCEL:
            self._on_accel(t_ns, v)

    def _on_gyro(self, t_ns: int, w: np.ndarray) -> None:
        w = w - self._gbias
        if self._last_gyr_t is not None:
            dt = (t_ns - self._last_gyr_t) * 1e-9
            if 0 < dt < 0.1:
                g = self.state.g_dev
                g = g - np.cross(w, g) * dt              # body rotation -> gravity rotates opposite
                self.state.g_dev = g / (np.linalg.norm(g) + 1e-12)
                wv = float(np.dot(w, self.state.g_dev))
                self.state.yaw_rate = wv
                self.state.heading += wv * dt
        self._gyro = w
        self._last_gyr_t = t_ns

    def _on_accel(self, t_ns: int, a: np.ndarray) -> None:
        c = self.cfg.imu
        st = self.state
        st.samples += 1
        st.t_ns = t_ns
        na = float(np.linalg.norm(a))
        if not self._g_init and na > 1:
            st.g_dev = a / na
            self._g_init = True
        elif abs(na - self.g) < 2.0:
            g = (1 - c.gravity_gain) * st.g_dev + c.gravity_gain * a / na
            st.g_dev = g / (np.linalg.norm(g) + 1e-12)
        tl = top_end_is_left(st.g_dev * self.g, self.cfg.geometry.screen_faces_user)
        st.landscape = tl is not None
        if tl is not None:
            st.top_left = tl
        av = float(np.dot(a, st.g_dev) - self.g)        # vertical specific force minus gravity
        if self.zi is None:
            self.zi = sosfilt_zi(self.sos) * av
        f, self.zi = sosfilt(self.sos, [av], zi=self.zi)
        f = float(f[0])
        self._av_window.append(av)
        if len(self._av_window) > 200:
            self._av_window.pop(0)
        st.acc_energy = float(np.std(self._av_window))
        # ---- stationarity (also used to learn the gyro bias)
        gyro_mag = float(np.linalg.norm(self._gyro))
        if st.acc_energy < 0.25 and gyro_mag < 0.08:
            if self._still_since is None:
                self._still_since = t_ns
            elif (t_ns - self._still_since) > 1e9:
                self._gbias = 0.99 * self._gbias + 0.01 * (self._gyro + self._gbias)
        else:
            self._still_since = None
        # ---- step detection on the band-passed vertical acceleration
        f2, f1 = self._f_prev
        self._a_min_since = min(self._a_min_since, f)
        is_peak = f1 > f2 and f1 >= f and f1 > c.step_threshold
        min_gap = c.step_min_interval_s * 1e9
        if is_peak and (self._last_step_ns is None or t_ns - self._last_step_ns >= min_gap):
            amp = max(f1 - self._a_min_since, 0.05)
            step_len = float(np.clip(c.weinberg_k * amp ** 0.25, 0.25, 1.0))
            if self._last_step_ns is not None:
                period = (t_ns - self._last_step_ns) * 1e-9
                inst = step_len / period if period < 1.5 else step_len / 0.6
                k = 1 - np.exp(-period / c.speed_tau_s)
                st.speed = float(st.speed + k * (inst - st.speed))
            st.pos_xy = st.pos_xy + step_len * np.array([np.cos(st.heading), np.sin(st.heading)])
            st.step_count += 1
            self._last_step_ns = t_ns
            self._a_min_since = np.inf
        if self._last_step_ns is None or (t_ns - self._last_step_ns) > c.stationary_timeout_s * 1e9:
            st.speed = 0.0
            st.stationary = True
        else:
            st.stationary = False
            # no step for longer than ~1.3 typical step periods: the user is stopping, decay
            since = (t_ns - self._last_step_ns) * 1e-9
            if since > 0.75:
                st.speed *= float(np.exp(-0.005 / 0.25))       # per-sample decay, tau = 0.25 s at 200 Hz
        self._f_prev = [f1, f]

    def snapshot(self) -> ImuState:
        s = self.state
        return ImuState(s.t_ns, s.g_dev.copy(), s.landscape, s.top_left, s.speed, s.yaw_rate, s.heading,
                        s.pos_xy.copy(), s.step_count, s.acc_energy, s.stationary, s.samples)


class ImuBuffer:
    """Re-orders IMU samples by timestamp and feeds them to the processor up to a time."""

    def __init__(self, proc: ImuProcessor):
        self.proc = proc
        self.pending: list[tuple[int, int, np.ndarray]] = []
        self.latest_t = 0

    def add(self, sensor: np.ndarray, t_ns: np.ndarray, xyz: np.ndarray) -> None:
        for s, t, v in zip(sensor, t_ns, xyz):
            self.pending.append((int(t), int(s), v))
        self.latest_t = max(self.latest_t, int(t_ns.max()) if len(t_ns) else 0)

    def advance_to(self, t_ns: int) -> ImuState:
        if self.pending:
            self.pending.sort(key=lambda e: e[0])
            k = 0
            while k < len(self.pending) and self.pending[k][0] <= t_ns:
                t, s, v = self.pending[k]
                self.proc.push(s, t, v)
                k += 1
            self.pending = self.pending[k:]
        return self.proc.snapshot()
