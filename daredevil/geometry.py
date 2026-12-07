"""Phone acoustic geometry and the image-source relations used by the estimators.

Canonical layout in the body frame P (x fwd, y left, z up), phone in landscape:

    left-end mic  M_L at y = +b/2          right-end mic M_R at y = -b/2
    left-end spk  S_L at y = +b/2 - e      right-end spk S_R at y = -b/2 + e

(``b`` = mic baseline, ``e`` = speaker-to-mic offset at the same end.)

Range convention: for every echo we measure the acoustic *path length* L from
the emission instant to the microphone and report the one-way-equivalent
"range" r = L / 2.  For a plane at perpendicular distance D, the image-source
method gives the earliest path between emitter s and mic m:

    left wall  (y = +D):  L = 2D - (y_s + y_m)        (maximise y_s over emitters)
    right wall (y = -D):  L = 2D + (y_s + y_m)        (minimise y_s over emitters)
    broadside  (x = +D, floor, ceiling, user's torso):  L ~= sqrt((2D)^2 + (y_s - y_m)^2)

so a side wall shows up in the two microphones with a *range difference*
r_R - r_L that has opposite sign for the left and the right wall and is zero
for broadside reflectors.  That inter-microphone delay is what lets a phone
with two end-fire microphones tell the left wall from the right wall.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config

LEFT, RIGHT, BROAD = "left", "right", "broad"


@dataclass
class PhoneGeometry:
    mic_y: np.ndarray        # canonical [left-end, right-end]
    emitter_y: np.ndarray    # y of every active emitter
    c: float                 # speed of sound

    @classmethod
    def from_config(cls, cfg: Config) -> "PhoneGeometry":
        g = cfg.geometry
        b, e = g.mic_baseline_m, g.speaker_mic_offset_m
        mic_y = np.array([+b / 2, -b / 2])
        em = g.emitters if g.emitters in ("both", "left_end", "right_end") else "both"
        return cls.for_emitters(cfg, em)

    @classmethod
    def for_emitters(cls, cfg: Config, emitters: str) -> "PhoneGeometry":
        """Geometry for 'both', 'left_end' or 'right_end' (canonical ends)."""
        g = cfg.geometry
        b, e = g.mic_baseline_m, g.speaker_mic_offset_m
        mic_y = np.array([+b / 2, -b / 2])
        spk = {"left_end": [+b / 2 - e], "right_end": [-b / 2 + e], "both": [+b / 2 - e, -b / 2 + e]}
        return cls(mic_y=mic_y, emitter_y=np.array(spk[emitters]), c=g.speed_of_sound())

    # ------------------------------------------------------------ direct path
    def direct_path_lengths(self) -> np.ndarray:
        """Shortest emitter->mic path per canonical mic (sets the range reference)."""
        return np.array([np.min(np.abs(self.emitter_y - ym)) for ym in self.mic_y])

    # ------------------------------------------------------------- side walls
    def side_offsets(self, side: str) -> np.ndarray:
        """Per-mic offset o_m such that the earliest echo of a wall at distance D has r_m = D + o_m."""
        if side == LEFT:
            ys = self.emitter_y.max()
            return -(ys + self.mic_y) / 2.0
        if side == RIGHT:
            ys = self.emitter_y.min()
            return (ys + self.mic_y) / 2.0
        if side == BROAD:
            return np.zeros(2)
        raise ValueError(side)

    def expected_delta(self, side: str) -> float:
        """Expected r_right_mic - r_left_mic for a reflector of the given class."""
        o = self.side_offsets(side)
        return float(o[1] - o[0])

    def distance_from_ranges(self, side: str, r: np.ndarray) -> float:
        """Invert ``r_m = D + o_m`` (least squares over both mics)."""
        return float(np.mean(np.asarray(r) - self.side_offsets(side)))


def detect_emitter(dp_lag_canonical: np.ndarray, cfg: Config, dp_amp_canonical: np.ndarray | None = None) -> str:
    """Which end emitted this frame, from the direct path at [left-end mic, right-end mic].

    With one active speaker the co-located microphone hears the direct path much
    louder (the Galaxy S26 measures 16-29 dB) and (b - 2e)/c earlier than the far
    microphone (~17 samples at 48 kHz for a 14.5 cm baseline).  The level contrast is
    used first: the far microphone's direct path can be so weak that its lag is
    noise (seen on the S26: the down-sweep, emitted at the right end, was taken for
    "both" or even "left_end" from the lags alone).  With both speakers active each
    microphone hears its own speaker loud and the two lags are equal.
    """
    g = cfg.geometry
    if dp_amp_canonical is not None:
        a = np.maximum(np.asarray(dp_amp_canonical, dtype=float), 1e-12)
        contrast = 20.0 * float(np.log10(a[0] / a[1]))
        if contrast >= g.emitter_contrast_db:
            return "left_end"
        if contrast <= -g.emitter_contrast_db:
            return "right_end"
    thr = 0.5 * (g.mic_baseline_m - 2 * g.speaker_mic_offset_m) / g.speed_of_sound() * cfg.audio.sample_rate
    d = float(dp_lag_canonical[0] - dp_lag_canonical[1])
    if d < -thr:
        return "left_end"
    if d > thr:
        return "right_end"
    return "both"


def canonical_channel_order(top_mic_channel: int, top_is_left: bool) -> list[int]:
    """Recorded-channel indices in canonical order ``[left-end mic, right-end mic]``."""
    other = 1 - top_mic_channel
    return [top_mic_channel, other] if top_is_left else [other, top_mic_channel]


def top_end_is_left(accel_dev: np.ndarray, screen_faces_user: bool = True) -> bool | None:
    """Decide from the gravity reaction which phone end points to the user's left.

    Android device axes: x right (portrait), y toward the top edge, z out of the
    screen.  In landscape with the screen facing the user and the top edge to
    the left, the device x axis points *up*, so the accelerometer reads
    ``a_x ~ +g``.  With the screen facing AWAY from the user (toward the path) the
    same gravity reading means the top edge is on the user's right.  Returns None
    when the phone is not clearly in landscape.
    """
    ax, ay = float(accel_dev[0]), float(accel_dev[1])
    norm = float(np.linalg.norm(accel_dev)) + 1e-9
    if abs(ax) / norm < 0.7 or abs(ay) / norm > 0.5:
        return None
    return (ax > 0) == screen_faces_user
