"""Physics-based echo estimator (no learning).

It serves three purposes: a fallback that works before any network is
trained, the source of the explicit "reflection peak" markers shown in the
visualiser (Test 2), and a sanity baseline the network must beat.

Algorithm per frame, on the canonical [left-end, right-end] dB profiles:

1. CA-CFAR peak detection in each microphone's range profile, with parabolic
   sub-bin refinement.
2. Pair peaks across the two microphones and classify each pair by the
   inter-microphone range difference  delta = r_right_mic - r_left_mic:
   ``+b/2`` -> LEFT wall, ``-b/2`` -> RIGHT wall, ``0`` -> broadside
   (frontal obstacle, floor, ceiling or the user's torso).  The expected
   deltas come from the image-source geometry in :mod:`daredevil.geometry`.
3. A plane's earliest echo is its perpendicular foot point, so the side-wall
   distance is the *nearest* confident pair of that class.
4. Broadside pairs coinciding with a side-wall distance are dropped as
   cross-talk (with two emitters, S_right -> left wall -> M_left looks broadside).
5. With a single emitter, an echo heard only by the microphone at the emitting
   end (the far port is shadowed by the phone body) is accepted as that side's
   wall.  Side candidates that sit where the wall-floor / wall-ceiling corner of
   a nearer candidate would be are removed (corners out-shout the flat wall).
6. All distances are corrected by the device's measured ranging bias
   (``geometry.range_offset_m``).

Frontal / clutter disambiguation needs time and motion, so it is done by the
front tracker in :mod:`daredevil.fusion`, not here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .geometry import BROAD, LEFT, RIGHT, PhoneGeometry


@dataclass
class Peak:
    r: float
    db: float


@dataclass
class Detection:
    cls: str
    distance: float
    strength_db: float
    sigma: float
    r_left_mic: float
    r_right_mic: float


@dataclass
class ClassicalOutput:
    peaks: list[list[Peak]]
    detections: list[Detection]
    left: Detection | None = None             # nearest confident detection (display / fallback)
    right: Detection | None = None
    broad: list[Detection] = field(default_factory=list)
    side_candidates: dict = field(default_factory=lambda: {LEFT: [], RIGHT: []})  # for gated association


class ClassicalEstimator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.geom = PhoneGeometry.from_config(cfg)
        d = cfg.dsp
        self.dr = d.range_bin_m
        self.r = (np.arange(d.n_bins()) + 0.5) * self.dr

    # ----------------------------------------------------------------- CFAR
    def detect_peaks(self, prof: np.ndarray) -> list[Peak]:
        c = self.cfg.classical
        g, n = c.cfar_guard_bins, c.cfar_train_bins
        R = len(prof)
        kernel = np.ones(2 * (g + n) + 1)
        kernel[n:n + 2 * g + 1] = 0
        num = np.convolve(prof, kernel, mode="same")
        cnt = np.convolve(np.ones(R), kernel, mode="same")
        local = num / np.maximum(cnt, 1)
        peaks: list[Peak] = []
        for k in range(1, R - 1):
            v = prof[k]
            if v < c.min_peak_db or self.r[k] < c.min_range_m:
                continue
            if not (v >= prof[k - 1] and v > prof[k + 1]):
                continue
            if v - local[k] < c.cfar_threshold_db:
                continue
            a, b_, cc = prof[k - 1], prof[k], prof[k + 1]
            den = a - 2 * b_ + cc
            off = 0.5 * (a - cc) / den if den < 0 else 0.0
            peaks.append(Peak(float(self.r[k] + np.clip(off, -0.5, 0.5) * self.dr), float(v)))
        peaks.sort(key=lambda p: -p.db)
        return sorted(peaks[: c.max_peaks], key=lambda p: p.r)

    def _guided_partners(self, prof: np.ndarray, pk: list[list[Peak]], geom: PhoneGeometry) -> None:
        """Add the other microphone's local maximum for strong unpartnered peaks.

        Interference between overlapping echoes can leave a real reflector 10-15 dB
        weaker in one microphone than the other, failing CFAR there; search that
        channel near the positions the three reflector classes predict.
        """
        c = self.cfg.classical
        tol = int(np.ceil(0.04 / self.dr))
        for src in (0, 1):
            dst = 1 - src
            for p in list(pk[src]):
                if p.db < c.min_peak_db + 6:
                    continue
                for cls in (LEFT, RIGHT, BROAD):
                    d = geom.expected_delta(cls) * (1 if src == 0 else -1)
                    target = p.r + d
                    if any(abs(q.r - target) <= 0.04 for q in pk[dst]):
                        break
                    k = int(round(target / self.dr - 0.5))
                    lo, hi = max(k - tol, 1), min(k + tol + 1, len(self.r) - 1)
                    if hi <= lo:
                        continue
                    kk = lo + int(np.argmax(prof[dst, lo:hi]))
                    v = prof[dst, kk]
                    if (v >= 0.7 * c.min_peak_db and v >= prof[dst, kk - 1] and v >= prof[dst, kk + 1]
                            and not any(abs(q.r - self.r[kk]) < 1.5 * self.dr for q in pk[dst])):
                        pk[dst].append(Peak(float(self.r[kk]), float(v)))
                        break
            pk[dst].sort(key=lambda q: q.r)

    # --------------------------------------------------------------- pairing
    def __call__(self, abs_db: np.ndarray, geom: PhoneGeometry | None = None) -> ClassicalOutput:
        """abs_db: canonical [left-end, right-end] dB profiles; geom: emitter geometry of this frame."""
        c = self.cfg.classical
        geom = geom or self.geom
        delta = {cls: geom.expected_delta(cls) for cls in (LEFT, RIGHT, BROAD)}
        pk = [self.detect_peaks(abs_db[0]), self.detect_peaks(abs_db[1])]
        self._guided_partners(abs_db, pk, geom)
        sig = c.lateral_sigma_m
        cands = []
        for i, a in enumerate(pk[0]):
            for j, b in enumerate(pk[1]):
                dlt = b.r - a.r
                for cls, exp in delta.items():
                    e = (dlt - exp) / sig
                    if abs(e) > 2.5:
                        continue
                    strength = min(a.db, b.db)
                    score = strength - 2.0 * e * e
                    # The microphone at the end facing a side wall hears it louder (end-fire
                    # directivity of the ports); penalise pairs contradicting that by > 3 dB.
                    if cls == LEFT:
                        score -= 3.0 * max(0.0, (b.db - a.db) - 3.0)
                    elif cls == RIGHT:
                        score -= 3.0 * max(0.0, (a.db - b.db) - 3.0)
                    cands.append((score, i, j, cls, strength))
        cands.sort(key=lambda x: -x[0])
        off = self.cfg.geometry.range_offset_m
        used_a, used_b = set(), set()
        dets: list[Detection] = []
        for score, i, j, cls, strength in cands:
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            r_pair = np.array([pk[0][i].r, pk[1][j].r])
            dist = geom.distance_from_ranges(cls, r_pair - off)
            sigma = 0.02 + 0.10 * float(np.exp(-(strength - c.min_peak_db) / 8.0))
            dets.append(Detection(cls, dist, strength, sigma, float(r_pair[0]), float(r_pair[1])))
        dets += self._single_mic(abs_db, pk, (used_a, used_b), geom)
        out = ClassicalOutput(peaks=pk, detections=dets)
        side = [d for d in dets if d.cls in (LEFT, RIGHT) and c.side_min_range_m <= d.distance <= c.side_max_range_m]
        for cls in (LEFT, RIGHT):
            cand = self._drop_corners(sorted([d for d in side if d.cls == cls], key=lambda d: d.distance))
            out.side_candidates[cls] = cand
            if cand:
                setattr(out, cls, min(cand, key=lambda d: d.distance))
        walls = [w.distance for w in (out.left, out.right) if w is not None]
        out.broad = [d for d in dets if d.cls == BROAD and c.front_min_range_m <= d.distance <= c.front_max_range_m
                     and all(abs(d.distance - w) > c.crosstalk_tol_m for w in walls)]
        return out

    # ------------------------------------------------------- single-mic walls
    def _single_mic(self, abs_db: np.ndarray, pk: list[list[Peak]], used: tuple[set, set],
                    geom: PhoneGeometry) -> list[Detection]:
        """Side-wall echoes heard only by the microphone at the (single) emitting end."""
        c = self.cfg.classical
        if len(geom.emitter_y) != 1:
            return []                          # both speakers active: side is ambiguous from one mic
        own, side = (0, LEFT) if geom.emitter_y[0] > 0 else (1, RIGHT)
        other = 1 - own
        o = geom.side_offsets(side)
        tol = int(np.ceil(0.05 / self.dr))
        g = self.cfg.geometry
        # floor and ceiling are broadside, but one port can sit in an interference null; a one-mic
        # echo at exactly those ranges is not evidence of a side wall
        planes = [h for h in (g.phone_height_m, g.ceiling_height_m - g.phone_height_m) if h > 0.2]
        out = []
        for idx, p in enumerate(pk[own]):
            if idx in used[own] or p.db < c.min_peak_db or p.r < c.min_range_m:
                continue
            if any(abs(p.r - g.range_offset_m - h) <= c.corner_tol_m for h in planes):
                continue
            target = p.r - o[own] + o[other]   # where the far microphone would hear the same wall
            k = int(round(target / self.dr - 0.5))
            lo, hi = max(k - tol, 0), min(k + tol + 1, abs_db.shape[1])
            if hi <= lo or float(np.max(abs_db[other, lo:hi])) > p.db - c.single_mic_margin_db:
                continue
            dist = float(p.r - self.cfg.geometry.range_offset_m - o[own])
            sigma = 0.04 + 0.10 * float(np.exp(-(p.db - c.min_peak_db) / 8.0))
            rl, rr = (p.r, float("nan")) if own == 0 else (float("nan"), p.r)
            out.append(Detection(side, dist, p.db, sigma, rl, rr))
        return out

    def _drop_corners(self, cand: list[Detection]) -> list[Detection]:
        """Remove candidates explained as the floor / ceiling corner of a nearer wall candidate."""
        g, tol = self.cfg.geometry, self.cfg.classical.corner_tol_m
        hs = [h for h in (g.phone_height_m, g.ceiling_height_m - g.phone_height_m) if h > 0.2]
        kept: list[Detection] = []
        for d in cand:                         # ascending distance
            if any(abs(d.distance - float(np.hypot(k.distance, h))) <= tol
                   for k in kept for h in hs if d.distance - k.distance > tol):
                continue
            kept.append(d)
        return kept
