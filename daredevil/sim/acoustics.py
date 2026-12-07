"""Image-source acoustic simulator for a handheld two-end phone sonar.

What is modelled (and why it matters for the real system):

* Rectangular reflecting planes (corridor walls, floor, ceiling, end wall,
  doors, a moving board, the user's own torso) with per-plane reflectivity,
  first- and second-order specular image sources with finite-extent validity
  checks (doorway openings, flutter echoes between parallel corridor walls).
* A person modelled as a vertical cylinder scatterer (weak, diffuse echo).
* Two emitters and two microphones at the phone's ends with cardioid-like
  end-fire directivity, spherical spreading, air absorption (~0.45 dB/m at
  20 kHz), loudspeaker high-frequency roll-off.
* Exact fractional delays and Doppler time-scaling (the sweep is evaluated
  analytically at warped times), which reproduces LFM range-Doppler coupling.
* Strong direct-path leakage plus device-specific chassis "ringing" taps
  (what the calibration template has to remove), mic self-noise, footstep
  impulses and clothing rustle while walking, int16 quantisation, clipping.

It is NOT a substitute for real measurements: no diffraction around door
frames, no frequency-dependent absorption of soft materials, no multipath from
furniture.  It exists to test the full pipeline end-to-end, to pre-train the
network before fine-tuning on real pseudo-labelled walks, and to demo the
visualiser without a phone.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..chirp import DOWN, UP, tx_waveform_continuous
from ..config import Config


# ------------------------------------------------------------------ objects
@dataclass
class Plane:
    center: np.ndarray
    normal: np.ndarray            # unit, pointing into the free space
    u: np.ndarray                 # in-plane unit axes
    v: np.ndarray
    hu: float                     # half extents (np.inf = unbounded)
    hv: float
    rho: float                    # amplitude reflection coefficient
    kind: str = "wall"            # wall_left|wall_right|floor|ceiling|front|door|torso|board
    second_order: bool = True     # participate in 2nd-order images

    def mirror(self, p: np.ndarray) -> np.ndarray:
        return p - 2.0 * np.dot(p - self.center, self.normal) * self.normal

    def side(self, p: np.ndarray) -> float:
        return float(np.dot(p - self.center, self.normal))

    def contains(self, q: np.ndarray, tol: float = 1e-6) -> bool:
        d = q - self.center
        return abs(np.dot(d, self.u)) <= self.hu + tol and abs(np.dot(d, self.v)) <= self.hv + tol

    def intersect(self, a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
        """Intersection of segment a->b with the (infinite) plane."""
        da, db = self.side(a), self.side(b)
        if da * db > 0 or da == db:
            return None
        t = da / (da - db)
        return a + t * (b - a)


@dataclass
class Cylinder:
    x: float
    y: float
    radius: float
    z0: float
    z1: float
    sigma: float = 0.12           # effective scattering length (m)
    kind: str = "person"


@dataclass
class Scene:
    planes: list[Plane] = field(default_factory=list)
    cylinders: list[Cylinder] = field(default_factory=list)


def axis_plane(axis: str, value: float, facing: int, lo: tuple, hi: tuple, rho: float, kind: str,
               second_order: bool = True) -> Plane:
    """Axis-aligned rectangle. axis in 'xyz' is the normal axis; lo/hi bound the other two axes."""
    ax = "xyz".index(axis)
    others = [i for i in range(3) if i != ax]
    c = np.zeros(3)
    c[ax] = value
    n = np.zeros(3)
    n[ax] = float(facing)
    u = np.zeros(3)
    v = np.zeros(3)
    u[others[0]] = 1.0
    v[others[1]] = 1.0
    c[others[0]] = 0.5 * (lo[0] + hi[0]) if np.isfinite(lo[0] + hi[0]) else 0.0
    c[others[1]] = 0.5 * (lo[1] + hi[1]) if np.isfinite(lo[1] + hi[1]) else 0.0
    hu = 0.5 * (hi[0] - lo[0]) if np.isfinite(hi[0] - lo[0]) else np.inf
    hv = 0.5 * (hi[1] - lo[1]) if np.isfinite(hi[1] - lo[1]) else np.inf
    return Plane(c, n, u, v, hu, hv, rho, kind, second_order)


# ------------------------------------------------------------------- device
@dataclass
class DeviceModel:
    """Acoustic model of the phone (positions in the body frame P)."""
    mic_y: np.ndarray                 # recorded-channel order: ch0 = top (left end), ch1 = bottom
    spk_y: np.ndarray
    spk_axis_sign: np.ndarray         # +1 radiates toward +y (left), -1 toward -y
    mic_axis_sign: np.ndarray
    k_path: float = 0.008             # spherical-spreading constant (amplitude * metre)
    dp_near: float = 0.25             # direct-path amplitude, co-located speaker->mic
    dp_far_shadow: float = 0.5        # body shadowing of the cross-phone direct path
    directivity_floor: float = 0.3
    tilt_db: float = 6.0              # loudspeaker roll-off 18 -> 21.5 kHz
    air_db_per_m: float = 0.45
    noise_rms: float = 2.5e-4         # mic self-noise (full-scale units, broadband)
    ringing: list = field(default_factory=list)   # (mic, delay_s, rel_gain complex)
    alternate: bool = False           # UP sweeps from speaker 0 (top end), DOWN from speaker 1

    @classmethod
    def from_config(cls, cfg: Config, seed: int = 7, emitters: str | None = None) -> "DeviceModel":
        g = cfg.geometry
        b, e = g.mic_baseline_m, g.speaker_mic_offset_m
        em = emitters or g.emitters
        spk = {"both": [b / 2 - e, -b / 2 + e], "alternate": [b / 2 - e, -b / 2 + e],
               "left_end": [b / 2 - e], "right_end": [-b / 2 + e]}[em]
        sign = [1.0 if s > 0 else -1.0 for s in spk]
        rng = np.random.default_rng(seed)
        ringing = []
        for m in range(2):
            for _ in range(4):
                delay = rng.uniform(0.15e-3, 0.9e-3)
                gain = 10 ** (rng.uniform(-42, -28) / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi))
                ringing.append((m, delay, gain))
        return cls(mic_y=np.array([b / 2, -b / 2]), spk_y=np.array(spk), spk_axis_sign=np.array(sign),
                   mic_axis_sign=np.array([1.0, -1.0]), ringing=ringing, alternate=(em == "alternate"))

    def active(self, emitter: int, polarity: int) -> bool:
        return (not self.alternate) or emitter == polarity

    def directivity(self, direction_body: np.ndarray, axis_sign: float) -> float:
        cos_t = axis_sign * direction_body[1] / (np.linalg.norm(direction_body) + 1e-12)
        return self.directivity_floor + (1 - self.directivity_floor) * 0.5 * (1 + cos_t)


@dataclass
class Path:
    emitter: int
    mic: int
    length: float
    rate: float                   # d(length)/dt  (m/s), for Doppler
    gain: float
    kind: str


# ----------------------------------------------------------------- renderer
class AcousticRenderer:
    def __init__(self, cfg: Config, device: DeviceModel, rng: np.random.Generator):
        self.cfg = cfg
        self.dev = device
        self.rng = rng
        self.fs = cfg.audio.sample_rate
        self.c = cfg.geometry.speed_of_sound()
        ch = cfg.chirp
        self.sweeps = {UP: (ch.f0_hz, ch.f1_hz), DOWN: (ch.f1_hz, ch.f0_hz)}

    # world positions of transducers for pose (pos, R) where R columns are body axes in world
    def _transducers(self, pos, R):
        spk = [pos + R @ np.array([0.0, y, 0.0]) for y in self.dev.spk_y]
        mic = [pos + R @ np.array([0.0, y, 0.0]) for y in self.dev.mic_y]
        return spk, mic

    def paths(self, scene: Scene, pos: np.ndarray, R: np.ndarray, scene_next: Scene | None = None,
              pos_next: np.ndarray | None = None, R_next: np.ndarray | None = None,
              dt: float = 1e-3) -> list[Path]:
        cur = self._paths_static(scene, pos, R)
        if pos_next is None:
            return cur
        nxt = self._paths_static(scene_next or scene, pos_next, R_next if R_next is not None else R)
        index = {(p.emitter, p.mic, p.kind, i): p for i, p in enumerate(nxt)}
        out = []
        for i, p in enumerate(cur):
            q = index.get((p.emitter, p.mic, p.kind, i))
            rate = (q.length - p.length) / dt if q is not None else 0.0
            out.append(Path(p.emitter, p.mic, p.length, rate, p.gain, p.kind))
        return out

    def _paths_static(self, scene: Scene, pos, R) -> list[Path]:
        spk, mic = self._transducers(pos, R)
        Rt = R.T
        out: list[Path] = []
        alpha = self.dev.air_db_per_m
        for si, s in enumerate(spk):
            for mi, m in enumerate(mic):
                # first-order specular images
                for pl in scene.planes:
                    if pl.side(s) <= 0 or pl.side(m) <= 0:
                        out.append(Path(si, mi, 0.0, 0.0, 0.0, pl.kind))   # keep index stable
                        continue
                    img = pl.mirror(s)
                    q = pl.intersect(img, m)
                    if q is None or not pl.contains(q):
                        out.append(Path(si, mi, 0.0, 0.0, 0.0, pl.kind))
                        continue
                    L = float(np.linalg.norm(m - img))
                    g = (self.dev.k_path * pl.rho / L
                         * self.dev.directivity(Rt @ (q - s), self.dev.spk_axis_sign[si])
                         * self.dev.directivity(Rt @ (q - m), self.dev.mic_axis_sign[mi])
                         * 10 ** (-alpha * L / 20))
                    out.append(Path(si, mi, L, 0.0, g, pl.kind))
                # second-order images (flutter between parallel walls, wall-floor corners)
                big = [p for p in scene.planes if p.second_order]
                for a in big:
                    for b in big:
                        if a is b:
                            continue
                        kind = f"{a.kind}>{b.kind}"
                        if a.side(s) <= 0 or b.side(m) <= 0:
                            out.append(Path(si, mi, 0.0, 0.0, 0.0, kind))
                            continue
                        i1 = a.mirror(s)
                        i2 = b.mirror(i1)
                        q2 = b.intersect(i2, m)
                        q1 = a.intersect(i1, q2) if q2 is not None else None
                        if q1 is None or not b.contains(q2) or not a.contains(q1):
                            out.append(Path(si, mi, 0.0, 0.0, 0.0, kind))
                            continue
                        L = float(np.linalg.norm(m - i2))
                        g = (self.dev.k_path * a.rho * b.rho / L
                             * self.dev.directivity(Rt @ (q1 - s), self.dev.spk_axis_sign[si])
                             * self.dev.directivity(Rt @ (q2 - m), self.dev.mic_axis_sign[mi])
                             * 10 ** (-alpha * L / 20))
                        out.append(Path(si, mi, L, 0.0, g, kind))
                # cylinders (people): specular point approximation
                for cy in scene.cylinders:
                    mid = 0.5 * (s + m)
                    d = np.array([mid[0] - cy.x, mid[1] - cy.y])
                    dn = np.linalg.norm(d)
                    if dn <= cy.radius:
                        out.append(Path(si, mi, 0.0, 0.0, 0.0, cy.kind))
                        continue
                    qxy = np.array([cy.x, cy.y]) + cy.radius * d / dn
                    q = np.array([qxy[0], qxy[1], np.clip(mid[2], cy.z0, cy.z1)])
                    r1, r2 = np.linalg.norm(q - s), np.linalg.norm(q - m)
                    L = float(r1 + r2)
                    g = (self.dev.k_path * 2 * cy.sigma / (r1 * r2 + 1e-9) * 0.5
                         * self.dev.directivity(Rt @ (q - s), self.dev.spk_axis_sign[si])
                         * self.dev.directivity(Rt @ (q - m), self.dev.mic_axis_sign[mi])
                         * 10 ** (-alpha * L / 20))
                    out.append(Path(si, mi, L, 0.0, g, cy.kind))
        return out

    def direct_paths(self) -> list[tuple[int, int, float, complex]]:
        """(emitter, mic, path length, complex gain) of leakage incl. chassis ringing."""
        out = []
        for si, sy in enumerate(self.dev.spk_y):
            for mi, my in enumerate(self.dev.mic_y):
                d = abs(sy - my)
                g = self.dev.dp_near * (0.032 / (d + 0.02))   # == dp_near at the 12 mm co-located offset
                if d > 0.05:
                    g *= self.dev.dp_far_shadow
                out.append((si, mi, d, complex(g)))
        return out

    # ------------------------------------------------------------- synthesis
    def render_chirp(self, out: np.ndarray, t_emit: float, polarity: int, paths: list[Path],
                     t_axis0: float) -> None:
        """Add one emitted sweep (all paths + direct path + ringing) into `out` [n, 2].

        ``t_axis0`` is the time of out[0]; ``t_emit`` the emission instant.
        """
        f_a, f_b = self.sweeps[polarity]
        ch = self.cfg.chirp
        dur = ch.duration_s
        n = out.shape[0]
        amp = ch.amplitude

        def add(mic: int, delay: float, gain: float, rate: float = 0.0, phase: float = 0.0):
            t0 = t_emit + delay
            i0 = int(np.floor((t0 - t_axis0) * self.fs)) - 1
            i1 = int(np.ceil((t0 + dur * 1.01 - t_axis0) * self.fs)) + 2
            i0, i1 = max(i0, 0), min(i1, n)
            if i1 <= i0:
                return
            t = t_axis0 + np.arange(i0, i1) / self.fs
            tau = (t - t0) * (1.0 - rate / self.c)          # Doppler time-scaling
            sig = tx_waveform_continuous(tau, f_a, f_b, dur, ch.taper, amp, self.dev.tilt_db, self.fs)
            if phase:
                # a phase-rotated copy (used for chassis ringing taps)
                sig_q = tx_waveform_continuous(tau + 0.25 / ((f_a + f_b) / 2), f_a, f_b, dur, ch.taper,
                                               amp, self.dev.tilt_db, self.fs)
                sig = np.cos(phase) * sig + np.sin(phase) * sig_q
            out[i0:i1, mic] += gain * sig

        for si, mi, d, g in self.direct_paths():
            if not self.dev.active(si, polarity):
                continue
            add(mi, d / self.c, abs(g))
            for (rm, rd, rg) in self.dev.ringing:
                if rm == mi and d < 0.05:
                    add(mi, d / self.c + rd, abs(g) * abs(rg), phase=float(np.angle(rg)))
        for p in paths:
            if p.gain <= 0 or not self.dev.active(p.emitter, polarity):
                continue
            add(p.mic, p.length / self.c, p.gain, p.rate)
