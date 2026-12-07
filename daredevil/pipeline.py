"""Per-frame orchestration: packets in -> fused acoustic-inertial state out.

The pipeline is transport-agnostic: the live UDP server, the offline replay
tool, the dataset builder and the tests all drive the same object, so what is
evaluated offline is exactly what runs live.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .chirp import ChirpBank
from .classical import ClassicalEstimator
from .clock import ClockSync, server_now_ns
from .config import Config
from .dsp import AudioRing, CIRProcessor, DirectPathTemplate, FrameSynchronizer
from .fusion import FrontCandidate, FrontTracker, LateralEKF, SideCandidate, WallMap
from .geometry import LEFT, RIGHT, PhoneGeometry, canonical_channel_order, detect_emitter
from .imu import ImuBuffer, ImuProcessor, ImuState
from .neural import NeuralEstimator, TargetEstimate
from .protocol import AudioPacket, EventPacket, ImuPacket


@dataclass
class PacketInfo:
    first_frame: int
    n: int
    capture_ns: int
    t_send: int
    t_recv: int                   # server_now_ns at arrival


@dataclass
class FrameOutput:
    state: dict                   # JSON-serialisable state for the visualiser / logs
    canonical_abs: np.ndarray     # [2, R]
    canonical_diff: np.ndarray    # [2, R]
    aux_imu: ImuState
    t_phone_ns: int
    polarity: int
    emitter: str
    valid: bool


class SonarPipeline:
    def __init__(self, cfg: Config, template: DirectPathTemplate | None = None,
                 model_path: str | None = None, clock: ClockSync | None = None, offline: bool = False):
        self.cfg = cfg
        self.offline = offline            # replaying a recording: server queueing time is not meaningful
        self.bank = ChirpBank(cfg)
        self.fs = cfg.audio.sample_rate
        self.template = template
        self.classical = ClassicalEstimator(cfg)
        self.geoms = {em: PhoneGeometry.for_emitters(cfg, em) for em in ("both", "left_end", "right_end")}
        self.clock = clock or ClockSync()
        self.neural: NeuralEstimator | None = None
        path = model_path or cfg.neural.model_path
        if path and cfg.neural.mode != "classical":
            self.neural = NeuralEstimator(cfg, path)
        if cfg.neural.mode == "neural" and self.neural is None:
            raise ValueError("neural.mode=neural but no model_path given")
        self.mode = ("hybrid" if cfg.neural.mode == "hybrid" else "neural") if self.neural else "classical"
        self.session = None
        self.hello: dict = {}
        self._init_state()

    def _init_state(self) -> None:
        """Everything that must start fresh for a new phone session."""
        cfg = self.cfg
        self.ring = AudioRing(cfg.audio.channels, self.fs * 6)
        self.sync = FrameSynchronizer(cfg, self.bank)
        self.cir = CIRProcessor(cfg, self.bank, self.sync, self.template)
        self.imu = ImuBuffer(ImuProcessor(cfg))
        self.lateral = LateralEKF(cfg)
        self.front = FrontTracker(cfg)
        if self.template is not None:
            for r in self.template.self_clutter:
                self.front.clutter.add_permanent(r)
        self.map = WallMap()
        if self.neural is not None:
            self.neural.history.buf.clear()
        self.packets: deque[PacketInfo] = deque(maxlen=4000)
        self.top_left = True
        self.emitter_votes = {0: deque(maxlen=9), 1: deque(maxlen=9)}
        self.events: list[dict] = []
        self.stats = Counter()
        self.seq_lo = self.seq_hi = None
        self.test_label = 0
        self.mark_count = 0

    # ------------------------------------------------------------- packets
    def reset_session(self, session: int) -> None:
        self._init_state()
        self.session = session

    def on_audio(self, pkt: AudioPacket, t_recv: int) -> None:
        h = pkt.header
        if self.session != h.session:
            self.reset_session(h.session)
        self.stats["audio_packets"] += 1
        self.ring.write(pkt.first_frame, pkt.samples)
        self.packets.append(PacketInfo(pkt.first_frame, pkt.samples.shape[0], pkt.capture_ns,
                                       h.t_send_ns, t_recv))

    def count_packet(self, seq: int) -> None:
        """Loss accounting over ALL datagram types (the phone uses one sequence counter)."""
        self.stats["packets"] += 1
        self.seq_lo = seq if self.seq_lo is None else min(self.seq_lo, seq)
        self.seq_hi = seq if self.seq_hi is None else max(self.seq_hi, seq)
        self.stats["seq_gaps"] = max(0, (self.seq_hi - self.seq_lo + 1) - self.stats["packets"])

    def on_imu(self, pkt: ImuPacket) -> None:
        self.stats["imu_samples"] += len(pkt.t_ns)
        self.imu.add(pkt.sensor, pkt.t_ns, pkt.xyz)

    def on_event(self, pkt: EventPacket, t_recv: int) -> None:
        ev = {"code": pkt.code, "value": pkt.value, "t_phone_ns": pkt.t_ns, "t_recv": t_recv,
              "text": pkt.text}
        self.events.append(ev)
        if pkt.code == 4:
            self.test_label = pkt.value
        if pkt.code == 1:
            self.mark_count += 1

    # ------------------------------------------------------ time mapping
    def _packet_for(self, sample: int) -> PacketInfo | None:
        for p in reversed(self.packets):
            if p.first_frame <= sample < p.first_frame + p.n:
                return p
        return None

    def sample_time_phone(self, sample: float) -> int | None:
        p = self._packet_for(int(sample))
        if p is None:
            return None
        if p.capture_ns >= 0:
            return int(p.capture_ns + (sample - p.first_frame) * 1e9 / self.fs)
        return int(p.t_send - (p.first_frame + p.n - sample) * 1e9 / self.fs)

    # ------------------------------------------------------------ process
    def process_available(self) -> list[FrameOutput]:
        outs = []
        while True:
            t0 = time.perf_counter_ns()
            fw = self.sync.step(self.ring)
            if fw is None:
                break
            outs.append(self._process_frame(fw, t0))
        return outs

    def _emitter(self, dp_lag_c: np.ndarray, polarity: int, dp_amp_c: np.ndarray | None = None) -> str:
        em = self.cfg.geometry.emitters
        if em != "auto":
            return em
        self.emitter_votes[polarity].append(detect_emitter(dp_lag_c, self.cfg, dp_amp_c))
        return Counter(self.emitter_votes[polarity]).most_common(1)[0][0]

    def _process_frame(self, fw, t_start: int) -> FrameOutput:
        cfg = self.cfg
        dp_abs = fw.start + float(np.mean(fw.dp_lag))
        t_frame = self.sample_time_phone(dp_abs)
        t_last = self.sample_time_phone(fw.last_sample)
        pkt_last = self._packet_for(fw.last_sample)
        t_frame = t_frame if t_frame is not None else 0
        imu_state = self.imu.advance_to(t_frame)
        if imu_state.top_left is not None:
            self.top_left = imu_state.top_left
        order = canonical_channel_order(cfg.geometry.top_mic_channel, self.top_left)
        dp_c = fw.dp_lag[order]
        emitter = self._emitter(dp_c, fw.polarity, fw.dp_amp[order])
        geom = self.geoms[emitter]
        dp_len_c = geom.direct_path_lengths()
        dp_len_rec = np.empty(2)
        dp_len_rec[order] = dp_len_c
        self.cir.set_dp_lengths(dp_len_rec)
        prof = self.cir.process(fw)
        abs_c, diff_c = prof.abs_db[order], prof.diff_db[order]
        t_dsp = time.perf_counter_ns()
        valid = fw.valid_fraction >= 1.0 - cfg.dsp.max_missing_fraction

        # ---------------------------------------------------------- estimators
        cls_out = self.classical(abs_c, geom)
        nn: dict[str, TargetEstimate] | None = None
        nn_ms = 0.0
        if self.neural is not None:
            nn = self.neural(abs_c, diff_c, imu_state, fw.polarity, emitter)
            nn_ms = self.neural.last_ms
        t_nn = time.perf_counter_ns()

        # ------------------------------------------------------------- fusion
        t_s = t_frame / 1e9
        thr = cfg.neural.presence_threshold
        side_c: dict[str, list[SideCandidate]] = {LEFT: [], RIGHT: []}
        front_c: list[FrontCandidate] = []
        if valid:
            if nn is None or self.mode == "hybrid":
                for side in (LEFT, RIGHT):
                    own = emitter == "both" or emitter == f"{side}_end"
                    side_c[side] += [SideCandidate(d.distance, d.sigma, own)
                                     for d in cls_out.side_candidates[side]]
                front_c += [FrontCandidate(d.distance, d.sigma, d.strength_db) for d in cls_out.broad]
            if nn is not None:
                for side in (LEFT, RIGHT):
                    e = nn[side]
                    if e.presence >= thr:
                        side_c[side].insert(0, SideCandidate(e.distance, e.sigma, True))
                e = nn["front"]
                if e.presence >= thr:
                    front_c.append(FrontCandidate(e.distance, e.sigma, 0.0, trusted=True))
        self.lateral.predict(t_s, imu_state.speed, imu_state.yaw_rate, imu_state.heading)
        if valid:
            self.lateral.update(t_s, side_c, imu_state.heading)
        lat = self.lateral.output(t_s)
        walls = dict(lat)
        if walls["d_left"] is None and cls_out.left is not None:      # before the EKF converges
            walls["d_left"] = cls_out.left.distance
        if walls["d_right"] is None and cls_out.right is not None:
            walls["d_right"] = cls_out.right.distance
        fr = self.front.step(t_s, front_c, imu_state.speed, lat["psi"] or 0.0, fw.polarity,
                             self._geometric_clutter(walls))
        self.map.step(t_s, imu_state.speed, imu_state.heading, lat["d_left"], lat["d_right"], fr["d_front"])
        t_end = time.perf_counter_ns()

        # ------------------------------------------------------------ latency
        lat_ms = {"acoustic_window_ms": (fw.last_sample - dp_abs) / self.fs * 1e3,
                  "matched_filter_ms": (t_dsp - t_start) / 1e6,
                  "neural_ms": nn_ms,
                  "estimator_ms": (t_nn - t_dsp) / 1e6 - nn_ms,
                  "filter_ms": (t_end - t_nn) / 1e6}
        if pkt_last is not None:
            if t_last is not None:
                lat_ms["capture_buffering_ms"] = (pkt_last.t_send - t_last) / 1e6
            off = self.clock.offset_ns(pkt_last.t_send)
            if off is not None:
                lat_ms["network_ms"] = (pkt_last.t_recv - (pkt_last.t_send + off)) / 1e6
            if not self.offline:
                t_start_epoch = server_now_ns() - (time.perf_counter_ns() - t_start)
                lat_ms["queue_ms"] = (t_start_epoch - pkt_last.t_recv) / 1e6
        parts = ["capture_buffering_ms", "network_ms", "matched_filter_ms", "neural_ms", "estimator_ms",
                 "filter_ms"] + ([] if self.offline else ["queue_ms"])
        if all(k in lat_ms for k in parts):
            lat_ms["echo_to_state_ms"] = float(sum(lat_ms[k] for k in parts))
            lat_ms["chirp_to_state_ms"] = lat_ms["echo_to_state_ms"] + lat_ms["acoustic_window_ms"]

        state = {
            "type": "state", "frame": fw.index, "t_phone_ns": int(t_frame), "t_server_ns": server_now_ns(),
            "polarity": fw.polarity, "emitter": emitter, "valid": bool(valid),
            "lock_db": round(fw.lock_quality_db, 1), "mode": self.mode, "test": self.test_label,
            "marks": self.mark_count,
            "dp_suppression_db": [round(float(x), 1) for x in prof.residual_dp_db[order]],
            "profiles": {"abs": np.round(abs_c).astype(int).tolist(),
                         "diff": np.round(diff_c).astype(int).tolist(),
                         "bin_m": cfg.dsp.range_bin_m},
            "peaks": [[[round(p.r, 3), round(p.db, 1)] for p in ch] for ch in cls_out.peaks],
            "detections": [{"cls": d.cls, "d": round(d.distance, 3), "db": round(d.strength_db, 1)}
                           for d in cls_out.detections],
            "nn": None if nn is None else {k: {"p": round(v.presence, 3), "d": round(v.distance, 3),
                                               "s": round(v.sigma, 3)} for k, v in nn.items()},
            "fused": {**{k: (None if v is None else round(float(v), 4)) for k, v in lat.items()},
                      "d_front": None if fr["d_front"] is None else round(fr["d_front"], 4),
                      "sigma_front": None if fr["sigma_front"] is None else round(fr["sigma_front"], 4),
                      "ttc": None if fr["ttc"] is None else round(fr["ttc"], 2),
                      "closing_speed": round(fr["closing_speed"], 3), "alert": fr["alert"],
                      "tracks": fr["tracks"]},
            "clutter": [round(r, 3) for r in self.front.clutter.ranges()],
            "imu": {"g": [round(float(x), 3) for x in imu_state.g_dev], "speed": round(imu_state.speed, 3),
                    "heading": round(imu_state.heading, 4), "yaw_rate": round(imu_state.yaw_rate, 4),
                    "steps": imu_state.step_count, "landscape": imu_state.landscape,
                    "top_left": self.top_left},
            "pose": {"x": round(float(self.map.pos[0]), 3), "y": round(float(self.map.pos[1]), 3),
                     "heading": round(self.map.heading, 4)},
            "latency": {k: round(float(v), 3) for k, v in lat_ms.items()},
            "stats": {"reacq": self.sync.reacquisitions, "dropped_frames": self.sync.frames_dropped_for_latency,
                      "seq_gaps": self.stats["seq_gaps"],
                      "lost_samples": self.ring.samples_lost,
                      "clock_rtt_ms": self.clock.last_rtt_ms, "clock_valid": self.clock.valid},
            "warnings": self._warnings(imu_state, fw, valid),
        }
        return FrameOutput(state, abs_c, diff_c, imu_state, int(t_frame), fw.polarity, emitter, bool(valid))

    def _geometric_clutter(self, lat: dict) -> list[float]:
        """Broadside echo ranges predicted by the room box: floor, ceiling, their flutter and
        the wall-floor / wall-ceiling corners (dihedral retro-reflectors)."""
        g = self.cfg.geometry
        h, up = g.phone_height_m, g.ceiling_height_m - g.phone_height_m
        out = [h, up, g.ceiling_height_m]
        inner = (g.mic_baseline_m - g.speaker_mic_offset_m) / 2
        for d in (lat.get("d_left"), lat.get("d_right")):
            if d is not None:
                out += [float(np.hypot(d, h)), float(np.hypot(d, up))]
                # equidistant walls make a left+right echo pair that mimics a broadside reflector
                out += [float(d), float(d - inner)]
        if lat.get("width"):
            out.append(float(lat["width"]))
        return out

    def _warnings(self, imu: ImuState, fw, valid: bool) -> list[str]:
        w = []
        if imu.samples and not imu.landscape:
            w.append("Hold the phone in LANDSCAPE, screen toward you (left/right needs the mic axis horizontal)")
        if not imu.samples:
            w.append("No IMU data received")
        if not valid:
            w.append("Audio gap / sync loss in this frame")
        if fw.lock_quality_db < self.cfg.dsp.sync_min_peak_db + 6:
            w.append("Weak direct path: check media volume and that the speaker is not covered")
        if self.cir.template is None:
            w.append("No direct-path calibration loaded (run: daredevil calibrate direct-path)")
        return w

    def map_snapshot(self) -> dict:
        return {"type": "map", "trail": self.map.trail[-1500:], "left": self.map.points["left"][-1500:],
                "right": self.map.points["right"][-1500:], "front": self.map.points["front"][-500:]}
