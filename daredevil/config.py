"""Central configuration.

Every tunable of the system lives here as a typed dataclass so that the live
server, the offline dataset builder, the simulator and the trainer all read the
*same* numbers.  ``Config.feature_hash()`` fingerprints every parameter that
changes the neural-network input tensor; the trained model stores that hash and
the server refuses to load a model trained on different features (prevents
silent train/serve skew).

Coordinate conventions used throughout the code base
---------------------------------------------------
Phone/body frame **P** (right-handed): ``x`` forward (out of the taped rear
camera), ``y`` to the user's left, ``z`` up.  The phone is held in *landscape*,
screen facing the user, so its long axis (and the two microphones at its two
ends) lies along ``y``.  "Canonical" channel order everywhere after the
synchroniser is ``[left-end mic, right-end mic]``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AudioConfig:
    sample_rate: int = 48_000
    channels: int = 2
    frames_per_packet: int = 240          # 5 ms of audio per UDP datagram (~1 kB, below Wi-Fi MTU)


@dataclass
class ChirpConfig:
    f0_hz: float = 18_000.0               # assignment: 18 kHz - 21.5 kHz
    f1_hz: float = 21_500.0
    duration_s: float = 0.010             # 480 samples, time-bandwidth product 35
    period_s: float = 0.040               # 25 Hz update rate, 6.9 m unambiguous range
    taper: float = 0.25                   # Tukey taper of the TX chirp (kills audible onset clicks)
    pattern: str = "updown"               # alternate up / down sweeps (see README §Chirp design)
    amplitude: float = 0.9                # digital full-scale fraction on the phone
    rx_window: str = "hann"               # amplitude weighting of the receive template (sidelobe control)

    def n_chirp(self, fs: int) -> int:
        return int(round(self.duration_s * fs))

    def n_period(self, fs: int) -> int:
        return int(round(self.period_s * fs))


@dataclass
class GeometryConfig:
    # Distance between the two microphone ports along the phone's long axis.
    # MEASURE THIS on your Galaxy S26 with a ruler (top-edge mic hole to bottom-edge mic hole).
    mic_baseline_m: float = 0.145
    # Distance from each loudspeaker port to the microphone port at the same end.
    speaker_mic_offset_m: float = 0.012
    # Which loudspeaker emitted each frame.  "auto" (default) detects it per frame from the
    # direct-path arrival times (the co-located mic hears the direct path ~17 samples before the
    # far mic).  Force with "both", "left_end" or "right_end".  The phone's TX mode (alternate
    # speakers per sweep, or both speakers) is chosen in the app and reported in HELLO.
    emitters: str = "auto"
    # "auto" decides by direct-path level first: one end this much louder than the other -> that end.
    emitter_contrast_db: float = 10.0
    # Which *recorded* channel index belongs to the microphone at the phone's TOP (earpiece) end.
    # Determined once with `daredevil calibrate channels`.
    top_mic_channel: int = 0
    # How the phone is held.  True: screen toward the user (default grip).  False: screen toward the
    # path - both loudspeakers then radiate forward, toward obstacles, instead of toward the user
    # (S26 field tests 2-3: frontal echoes were weak with the screen facing the user).
    screen_faces_user: bool = True
    phone_height_m: float = 1.25          # phone height above the floor while walking (tape-measure it)
    ceiling_height_m: float = 2.60
    temperature_c: float = 22.0
    # Constant ranging bias of this phone: measured echo range minus true range.  Structure-borne
    # sound through the chassis reaches the far microphone before the airborne direct path, so the
    # time-zero reference is early and every echo reads slightly long.  Measure it once against a
    # tape-measured wall with `daredevil calibrate range-offset` (stored in calibration/device.yaml).
    range_offset_m: float = 0.0

    def speed_of_sound(self) -> float:
        return 331.3 * (1.0 + self.temperature_c / 273.15) ** 0.5


@dataclass
class DSPConfig:
    highpass_hz: float = 15_000.0
    highpass_order: int = 4
    max_range_m: float = 4.0              # one-way range covered by the profiles (160 bins)
    range_bin_m: float = 0.025            # ~2x oversampling of the 4.9 cm chirp resolution
    pre_samples: int = 96                 # samples kept before the direct-path peak
    blind_range_m: float = 0.10           # one-way range blanked after direct-path removal
    near_zone_m: float = 0.10             # CLEAN fallback removes impulses inside this one-way range
    clean_iterations: int = 4
    background_tau_s: float = 1.5         # envelope background for the motion ("diff") channel
    sync_search_samples: int = 32         # +/- search around the predicted direct-path peak
    sync_acquire_db: float = 24.0         # direct-path pair over median needed to acquire lock
    sync_min_peak_db: float = 12.0        # direct-path peak over median to stay locked
    sync_pll_gain: float = 0.25
    sync_pll_rate_gain: float = 0.02
    sync_max_misses: int = 6
    floor_percentile: float = 30.0        # clutter/noise floor = this percentile of the profile (r >= 0.3 m)
    db_ceiling: float = 60.0              # profile dB above floor mapped to [0, 1]
    diff_ceiling_db: float = 30.0
    max_missing_fraction: float = 0.05    # drop frame if more samples than this were lost
    jitter_wait_ms: float = 30.0          # wait this long for late/re-ordered packets before giving up
    # far-mic direct path this much weaker than the near mic -> its lag is set geometrically
    far_lag_override_db: float = 24.0

    def n_bins(self) -> int:
        return int(round(self.max_range_m / self.range_bin_m))


@dataclass
class ClassicalConfig:
    cfar_guard_bins: int = 2
    cfar_train_bins: int = 10
    cfar_threshold_db: float = 6.0
    min_peak_db: float = 12.0             # absolute floor: peaks must exceed noise by this much
    max_peaks: int = 10
    lateral_sigma_m: float = 0.018        # std of inter-mic range difference used for side classification
    min_range_m: float = 0.15
    side_max_range_m: float = 3.0
    # Hand-held, the fingers, palm and forearm echo from 0.1-0.25 m beside the phone ends and move
    # with the grip, so calibration cannot cancel them (S26 field sessions).  Side walls are only
    # reported beyond this range; Test 1 lanes keep the phone >= 0.45 m from the walls.
    side_min_range_m: float = 0.30
    # The same grip/torso echoes appear broadside (straight ahead or behind - a two-mic array cannot
    # tell which) at 0.15-0.25 m and raised false "obstacle 0.21 m" alarms hand-held.  Frontal
    # echoes are only tracked beyond this range; the alarm (1.2 m) has fired long before.
    front_min_range_m: float = 0.30
    front_max_range_m: float = 3.8
    crosstalk_tol_m: float = 0.05         # broadside echo this close to a side wall is cross-talk
    # A side wall can be heard by only the microphone at the emitting end (the phone body shadows the
    # far port).  Accept such a single-microphone echo as that side's wall when the far microphone
    # is at least this much quieter at the position the wall would predict.
    single_mic_margin_db: float = 8.0
    # The wall-floor and wall-ceiling corners (dihedral retro-reflectors) are often louder than the
    # flat wall.  Drop a side candidate lying within this tolerance of hypot(D, h) for a nearer
    # candidate D on the same side, h = phone height or ceiling clearance.
    corner_tol_m: float = 0.08


@dataclass
class ImuConfig:
    gravity: float = 9.80665
    gravity_gain: float = 0.02            # complementary filter accelerometer weight per sample
    step_min_interval_s: float = 0.30
    step_threshold: float = 0.6           # m/s^2 band-passed vertical acceleration peak
    weinberg_k: float = 0.40              # step length = K * (a_max - a_min) ** 0.25; calibrate per user
    stationary_timeout_s: float = 1.3
    speed_tau_s: float = 0.6
    landscape_min_ratio: float = 0.7      # |g_x| / g required to call the phone "landscape"


@dataclass
class FusionConfig:
    # Lateral EKF  x = [y (lateral offset, + left), W (corridor width), psi (heading vs corridor)]
    q_y: float = 0.20                     # m / sqrt(s)
    q_w: float = 0.03
    q_psi: float = 0.15                   # rad / sqrt(s)
    meas_sigma_floor_m: float = 0.025
    gate_chi2: float = 9.0
    reinit_after: int = 6
    turn_reset_rad: float = 0.8
    # Frontal multi-target tracker  x = [d (range), w (target's own radial velocity)]
    front_q_w: float = 0.5
    front_w_decay: float = 0.9
    front_gate_m: float = 0.25
    front_confirm_m: int = 2              # M-of-N confirmation
    front_confirm_n: int = 3
    front_max_miss: int = 5               # ~200 ms of coasting before a track is dropped
    front_alert_m: float = 1.2
    ttc_alert_s: float = 1.5
    clutter_tol_m: float = 0.08
    clutter_learn_speed: float = 0.35     # m/s: only learn static broadside clutter while walking
    clutter_decay_s: float = 20.0


@dataclass
class NeuralConfig:
    model_path: str = ""                  # model.onnx produced by training/train.py
    history: int = 8                      # frames of context fed to the network (320 ms)
    mode: str = "auto"                    # auto | neural | classical | hybrid
    presence_threshold: float = 0.5
    local_window_bins: int = 6            # local soft-argmax half window


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    udp_port: int = 9100
    http_port: int = 8080
    frames_port: int = 9101               # TCP, COLLECT mode only (offline camera labels)
    record: bool = True
    sessions_dir: str = "sessions"
    calibration_path: str = "calibration/device.npz"
    udp_rcvbuf_bytes: int = 4 * 1024 * 1024
    ws_max_buffer_bytes: int = 512 * 1024  # drop viz frames for slow browsers instead of queuing


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    chirp: ChirpConfig = field(default_factory=ChirpConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    dsp: DSPConfig = field(default_factory=DSPConfig)
    classical: ClassicalConfig = field(default_factory=ClassicalConfig)
    imu: ImuConfig = field(default_factory=ImuConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    neural: NeuralConfig = field(default_factory=NeuralConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path | None = None, overrides: dict | None = None) -> "Config":
        cfg = cls()
        if path:
            with open(path, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            _update(cfg, data, prefix="")
        if overrides:
            _update(cfg, overrides, prefix="")
        cfg.validate()
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)

    def copy(self) -> "Config":
        return copy.deepcopy(self)

    def validate(self) -> None:
        fs = self.audio.sample_rate
        c = self.chirp
        if not (0 < c.f0_hz < fs / 2 and 0 < c.f1_hz < fs / 2):
            raise ValueError("chirp band must lie below Nyquist")
        if c.duration_s >= c.period_s:
            raise ValueError("chirp duration must be shorter than the repetition period")
        unamb = self.geometry.speed_of_sound() * c.period_s / 2.0
        if self.dsp.max_range_m >= unamb:
            raise ValueError(f"max_range_m={self.dsp.max_range_m} exceeds unambiguous range {unamb:.2f} m")
        if self.audio.channels != 2:
            raise ValueError("the server expects stereo capture (2 channels)")
        if self.geometry.emitters not in ("auto", "both", "left_end", "right_end"):
            raise ValueError("geometry.emitters must be auto|both|left_end|right_end")
        if self.neural.mode not in ("auto", "neural", "classical", "hybrid"):
            raise ValueError("neural.mode must be auto|neural|classical|hybrid")

    def feature_hash(self) -> str:
        """Fingerprint of everything that defines the network input tensor."""
        relevant = {
            "audio": asdict(self.audio),
            "chirp": asdict(self.chirp),
            "dsp": {k: v for k, v in asdict(self.dsp).items()
                    if k in ("highpass_hz", "highpass_order", "max_range_m", "range_bin_m",
                             "blind_range_m", "background_tau_s", "db_ceiling", "diff_ceiling_db",
                             "floor_percentile")},
            "history": self.neural.history,
        }
        blob = json.dumps(relevant, sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:12]


def _update(obj: Any, data: dict, prefix: str) -> None:
    names = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in names:
            raise KeyError(f"unknown config key '{prefix}{key}'")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"config section '{prefix}{key}' must be a mapping")
            _update(current, value, prefix=f"{prefix}{key}.")
        else:
            typ = type(current)
            if typ is bool:
                value = bool(value)
            elif typ in (int, float) and value is not None:
                value = typ(value)
            setattr(obj, key, value)
