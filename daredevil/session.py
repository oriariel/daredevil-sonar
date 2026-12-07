"""Session recording and offline replay.

A session folder (``sessions/<UTC time>_<session id>/``) contains:

* ``packets.bin``   every UDP datagram exactly as received: ``<q recv_ns><I len><bytes>``.
                    This is the canonical raw record; everything else can be regenerated
                    from it with any configuration (``daredevil replay``).
* ``meta.json``     HELLO payload, server config, calibration and model used.
* ``estimates.csv`` one row per chirp frame: fused outputs, network outputs, latency audit.
* ``events.csv``    MARK / START / STOP / TEST_LABEL events from the phone.
* ``frames/``       COLLECT mode only: JPEG camera frames + ``frames.csv`` (timestamps,
                    intrinsics) for offline pseudo-labelling.  Never present in LIVE sessions.
"""
from __future__ import annotations

import csv
import json
import struct
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from . import protocol as P
from .config import Config

REC = struct.Struct("<qI")

ESTIMATE_COLUMNS = [
    "frame", "t_phone_ns", "t_server_ns", "polarity", "emitter", "valid", "lock_db", "test", "marks",
    "d_left", "d_right", "width", "sigma_left", "sigma_right", "lateral", "psi",
    "d_front", "sigma_front", "alert", "ttc", "closing_speed",
    "nn_left_p", "nn_left_d", "nn_right_p", "nn_right_d", "nn_front_p", "nn_front_d",
    "speed", "heading", "steps", "landscape", "pose_x", "pose_y",
    "capture_buffering_ms", "network_ms", "queue_ms", "matched_filter_ms", "neural_ms", "estimator_ms",
    "filter_ms", "acoustic_window_ms", "echo_to_state_ms", "chirp_to_state_ms", "viz_ms",
]


def flatten_state(s: dict) -> dict:
    f = s["fused"]
    nn = s.get("nn") or {}
    lat = s.get("latency", {})
    row = {"frame": s["frame"], "t_phone_ns": s["t_phone_ns"], "t_server_ns": s["t_server_ns"],
           "polarity": s["polarity"], "emitter": s["emitter"], "valid": int(s["valid"]),
           "lock_db": s["lock_db"], "test": s.get("test", 0), "marks": s.get("marks", 0)}
    for k in ("d_left", "d_right", "width", "sigma_left", "sigma_right", "lateral", "psi", "d_front",
              "sigma_front", "ttc", "closing_speed"):
        row[k] = f.get(k)
    row["alert"] = int(bool(f.get("alert")))
    for t in ("left", "right", "front"):
        row[f"nn_{t}_p"] = nn.get(t, {}).get("p")
        row[f"nn_{t}_d"] = nn.get(t, {}).get("d")
    imu = s["imu"]
    row.update({"speed": imu["speed"], "heading": imu["heading"], "steps": imu["steps"],
                "landscape": int(imu["landscape"]), "pose_x": s["pose"]["x"], "pose_y": s["pose"]["y"]})
    for k in ESTIMATE_COLUMNS[33:]:
        row[k] = lat.get(k)
    return row


class SessionRecorder:
    def __init__(self, root: str | Path, enabled: bool = True):
        self.root = Path(root)
        self.enabled = enabled
        self.dir: Path | None = None
        self._pk = self._est = self._ev = self._fr = None
        self._est_w = self._ev_w = self._fr_w = None
        self.session_id = None

    def start(self, session_id: int, meta: dict) -> Path | None:
        if not self.enabled:
            return None
        self.close()
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        self.dir = self.root / f"{stamp}_{session_id:08x}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        self._pk = open(self.dir / "packets.bin", "ab", buffering=1 << 16)
        self._est = open(self.dir / "estimates.csv", "w", newline="")
        self._est_w = csv.DictWriter(self._est, ESTIMATE_COLUMNS, extrasaction="ignore")
        self._est_w.writeheader()
        self._ev = open(self.dir / "events.csv", "w", newline="")
        self._ev_w = csv.writer(self._ev)
        self._ev_w.writerow(["t_phone_ns", "t_recv_ns", "code", "value", "text"])
        self.session_id = session_id
        return self.dir

    def update_meta(self, **kw) -> None:
        if self.dir is None:
            return
        path = self.dir / "meta.json"
        meta = json.loads(path.read_text())
        meta.update(kw)
        path.write_text(json.dumps(meta, indent=2, default=str))

    def packet(self, t_recv: int, data: bytes) -> None:
        if self._pk:
            self._pk.write(REC.pack(t_recv, len(data)) + data)

    def state(self, state: dict) -> None:
        if self._est_w:
            self._est_w.writerow(flatten_state(state))

    def event(self, ev: dict) -> None:
        if self._ev_w:
            self._ev_w.writerow([ev["t_phone_ns"], ev["t_recv"], ev["code"], ev["value"], ev.get("text", "")])
            self._ev.flush()

    def frame(self, f: P.CameraFrame) -> None:
        if self.dir is None:
            return
        fdir = self.dir / "frames"
        if self._fr is None:
            fdir.mkdir(exist_ok=True)
            self._fr = open(fdir / "frames.csv", "w", newline="")
            self._fr_w = csv.writer(self._fr)
            self._fr_w.writerow(["file", "t_capture_ns", "width", "height", "rotation_deg", "ts_source",
                                 "fx", "fy", "cx", "cy"])
        name = f"{f.t_capture_ns}.jpg"
        (fdir / name).write_bytes(f.jpeg)
        self._fr_w.writerow([name, f.t_capture_ns, f.width, f.height, f.rotation_deg, f.ts_source,
                             f.fx, f.fy, f.cx, f.cy])
        self._fr.flush()

    def flush(self) -> None:
        for fh in (self._pk, self._est, self._ev, self._fr):
            if fh:
                fh.flush()

    def close(self) -> None:
        for fh in (self._pk, self._est, self._ev, self._fr):
            if fh:
                fh.close()
        self._pk = self._est = self._ev = self._fr = None
        self._est_w = self._ev_w = self._fr_w = None


# ------------------------------------------------------------------ reading
def iter_packets(path: str | Path) -> Iterator[tuple[int, bytes]]:
    path = Path(path)
    if path.is_dir():
        path = path / "packets.bin"
    with open(path, "rb") as fh:
        while True:
            head = fh.read(REC.size)
            if len(head) < REC.size:
                return
            t, n = REC.unpack(head)
            data = fh.read(n)
            if len(data) < n:
                return
            yield t, data


def write_packets(path: str | Path, packets: list[tuple[int, bytes]]) -> None:
    with open(path, "wb") as fh:
        for t, d in packets:
            fh.write(REC.pack(t, len(d)) + d)


def load_audio_imu(session_dir: str | Path) -> dict:
    """Reassemble the contiguous int16 audio stream, IMU samples and events of a session."""
    chunks = {}
    imu_s, imu_t, imu_v = [], [], []
    events = []
    hello = {}
    for _, data in iter_packets(session_dir):
        try:
            pkt = P.parse(data)
        except P.ProtocolError:
            continue
        if isinstance(pkt, P.AudioPacket):
            chunks[pkt.first_frame] = (pkt.samples, pkt.capture_ns)
        elif isinstance(pkt, P.ImuPacket):
            imu_s.append(pkt.sensor)
            imu_t.append(pkt.t_ns)
            imu_v.append(pkt.xyz)
        elif isinstance(pkt, P.EventPacket):
            events.append((pkt.t_ns, pkt.code, pkt.value, pkt.text))
        elif isinstance(pkt, P.JsonPacket) and pkt.header.ptype == P.PacketType.HELLO:
            hello = pkt.payload
    if not chunks:
        raise ValueError(f"no audio in {session_dir}")
    first = min(chunks)
    last = max(k + v[0].shape[0] for k, v in chunks.items())
    audio = np.zeros((last - first, 2), np.int16)
    for k, (smp, _) in chunks.items():
        audio[k - first:k - first + smp.shape[0]] = smp
    k0 = min(chunks)
    cap0 = chunks[k0][1]
    imu = {}
    if imu_t:
        s = np.concatenate(imu_s)
        t = np.concatenate(imu_t)
        v = np.concatenate(imu_v)
        order = np.argsort(t, kind="stable")
        imu = {"sensor": s[order], "t_ns": t[order], "xyz": v[order]}
    return {"audio": audio, "first_frame": first, "capture_ns0": cap0, "imu": imu, "events": events,
            "hello": hello}


def replay(session_dir: str | Path, cfg: Config, template=None, model_path: str | None = None):
    """Run the live pipeline over a recorded session; returns the pipeline and its frame outputs."""
    from .pipeline import SonarPipeline
    pl = SonarPipeline(cfg, template=template, model_path=model_path, offline=True)
    outs = []
    for t_recv, data in iter_packets(session_dir):
        try:
            pkt = P.parse(data)
        except P.ProtocolError:
            continue
        pl.count_packet(pkt.header.seq)      # one counter for ALL datagram types
        if isinstance(pkt, P.AudioPacket):
            pl.on_audio(pkt, t_recv)
            outs += pl.process_available()
        elif isinstance(pkt, P.ImuPacket):
            pl.on_imu(pkt)
        elif isinstance(pkt, P.EventPacket):
            pl.on_event(pkt, t_recv)
        elif isinstance(pkt, P.SyncPacket) and pkt.header.ptype == P.PacketType.SYNC_REPORT:
            pl.clock.add(*pkt.times)
    return pl, outs
