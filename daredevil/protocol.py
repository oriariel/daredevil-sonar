"""Binary wire protocol between the phone and the compute server.

All integers little-endian.  Every UDP datagram starts with a 24-byte header::

    magic    4s   b"DDVL"
    version  u8   PROTOCOL_VERSION
    type     u8   PacketType
    flags    u16  bit0 LIVE (camera disabled), bit1 COLLECT (camera allowed, offline labels)
    session  u32  random id chosen by the phone when streaming starts
    seq      u32  per-session datagram counter (loss accounting)
    t_send   i64  phone CLOCK_BOOTTIME (elapsedRealtimeNanos) when the datagram was sent

See docs/PROTOCOL.md for the payload of each type.  ``android/.../Protocol.kt``
mirrors this file; ``tests/test_kotlin_parity.py`` cross-checks the two.
"""
from __future__ import annotations

import enum
import json
import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"DDVL"
FRAME_MAGIC = b"DDVF"
PROTOCOL_VERSION = 1

HEADER = struct.Struct("<4sBBHIIq")              # 24 bytes
AUDIO_HDR = struct.Struct("<QqHBB")              # 20 bytes
IMU_HDR = struct.Struct("<H2x")                  # 4 bytes
IMU_SAMPLE = struct.Struct("<B3xqfff")           # 24 bytes
EVENT_HDR = struct.Struct("<Hiq")                # 14 bytes
SYNC_REQ = struct.Struct("<q")
SYNC_RESP = struct.Struct("<qqq")
SYNC_REPORT = struct.Struct("<qqqq")
# TCP camera frame (COLLECT mode only): u32 total length prefix, then:
FRAME_HDR = struct.Struct("<4sIIqHHhB3xffffI")   # 50 bytes, followed by JPEG bytes

FLAG_LIVE = 0x1
FLAG_COLLECT = 0x2

SAMPLE_FMT_S16 = 1


class PacketType(enum.IntEnum):
    HELLO = 1
    AUDIO = 2
    IMU = 3
    EVENT = 4
    SYNC_REQ = 5
    SYNC_RESP = 6
    SYNC_REPORT = 7
    STATS = 8


class SensorType(enum.IntEnum):
    ACCEL = 1
    GYRO = 2


class EventCode(enum.IntEnum):
    MARK = 1            # volume-up / MARK button: ground-truth segment boundary
    START = 2
    STOP = 3
    TEST_LABEL = 4      # value = test number (1..3), shown in the visualizer
    NOTE = 5


@dataclass
class Header:
    ptype: int
    flags: int
    session: int
    seq: int
    t_send_ns: int
    version: int = PROTOCOL_VERSION


@dataclass
class AudioPacket:
    header: Header
    first_frame: int
    capture_ns: int           # BOOTTIME of the first sample, -1 if unknown
    samples: np.ndarray       # int16 [n_frames, n_channels]


@dataclass
class ImuPacket:
    header: Header
    sensor: np.ndarray        # uint8 [n]
    t_ns: np.ndarray          # int64 [n]
    xyz: np.ndarray           # float32 [n, 3]


@dataclass
class EventPacket:
    header: Header
    code: int
    value: int
    t_ns: int
    text: str = ""


@dataclass
class JsonPacket:
    header: Header
    payload: dict = field(default_factory=dict)


@dataclass
class SyncPacket:
    header: Header
    times: tuple


class ProtocolError(ValueError):
    pass


# ---------------------------------------------------------------- decoding
def parse_header(buf: bytes) -> Header:
    if len(buf) < HEADER.size:
        raise ProtocolError("datagram shorter than header")
    magic, ver, ptype, flags, session, seq, t_send = HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r}")
    if ver != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported protocol version {ver}")
    return Header(ptype, flags, session, seq, t_send, ver)


def parse(buf: bytes):
    h = parse_header(buf)
    off = HEADER.size
    t = h.ptype
    if t == PacketType.AUDIO:
        first, cap, n, ch, fmt = AUDIO_HDR.unpack_from(buf, off)
        off += AUDIO_HDR.size
        if fmt != SAMPLE_FMT_S16:
            raise ProtocolError(f"unsupported sample format {fmt}")
        need = n * ch * 2
        if len(buf) - off != need:
            raise ProtocolError(f"audio payload {len(buf) - off} B, expected {need} B")
        samples = np.frombuffer(buf, dtype="<i2", count=n * ch, offset=off).reshape(n, ch)
        return AudioPacket(h, first, cap, samples)
    if t == PacketType.IMU:
        (n,) = IMU_HDR.unpack_from(buf, off)
        off += IMU_HDR.size
        if len(buf) - off != n * IMU_SAMPLE.size:
            raise ProtocolError("imu payload size mismatch")
        dt = np.dtype([("sensor", "u1"), ("pad", "V3"), ("t", "<i8"), ("xyz", "<f4", (3,))])
        arr = np.frombuffer(buf, dtype=dt, count=n, offset=off)
        return ImuPacket(h, arr["sensor"].copy(), arr["t"].copy(), arr["xyz"].copy())
    if t == PacketType.EVENT:
        code, value, t_ns = EVENT_HDR.unpack_from(buf, off)
        text = buf[off + EVENT_HDR.size:].decode("utf-8", errors="replace")
        return EventPacket(h, code, value, t_ns, text)
    if t in (PacketType.HELLO, PacketType.STATS):
        try:
            payload = json.loads(buf[off:].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError(f"bad json payload: {exc}") from exc
        return JsonPacket(h, payload)
    if t == PacketType.SYNC_REQ:
        return SyncPacket(h, SYNC_REQ.unpack_from(buf, off))
    if t == PacketType.SYNC_RESP:
        return SyncPacket(h, SYNC_RESP.unpack_from(buf, off))
    if t == PacketType.SYNC_REPORT:
        return SyncPacket(h, SYNC_REPORT.unpack_from(buf, off))
    raise ProtocolError(f"unknown packet type {t}")


# ---------------------------------------------------------------- encoding
def _hdr(ptype: int, flags: int, session: int, seq: int, t_send_ns: int) -> bytes:
    return HEADER.pack(MAGIC, PROTOCOL_VERSION, int(ptype), flags, session, seq, t_send_ns)


def encode_audio(flags, session, seq, t_send_ns, first_frame, capture_ns, samples: np.ndarray) -> bytes:
    samples = np.ascontiguousarray(samples, dtype="<i2")
    n, ch = samples.shape
    return (_hdr(PacketType.AUDIO, flags, session, seq, t_send_ns)
            + AUDIO_HDR.pack(first_frame, capture_ns, n, ch, SAMPLE_FMT_S16) + samples.tobytes())


def encode_imu(flags, session, seq, t_send_ns, sensor, t_ns, xyz) -> bytes:
    parts = [_hdr(PacketType.IMU, flags, session, seq, t_send_ns), IMU_HDR.pack(len(sensor))]
    for s, t, v in zip(sensor, t_ns, xyz):
        parts.append(IMU_SAMPLE.pack(int(s), int(t), float(v[0]), float(v[1]), float(v[2])))
    return b"".join(parts)


def encode_event(flags, session, seq, t_send_ns, code, value, t_ns, text="") -> bytes:
    return (_hdr(PacketType.EVENT, flags, session, seq, t_send_ns)
            + EVENT_HDR.pack(int(code), int(value), int(t_ns)) + text.encode("utf-8"))


def encode_json(ptype, flags, session, seq, t_send_ns, payload: dict) -> bytes:
    return _hdr(ptype, flags, session, seq, t_send_ns) + json.dumps(payload).encode("utf-8")


def encode_sync(ptype, flags, session, seq, t_send_ns, times) -> bytes:
    st = {PacketType.SYNC_REQ: SYNC_REQ, PacketType.SYNC_RESP: SYNC_RESP,
          PacketType.SYNC_REPORT: SYNC_REPORT}[PacketType(ptype)]
    return _hdr(ptype, flags, session, seq, t_send_ns) + st.pack(*[int(x) for x in times])


# ------------------------------------------------------------- camera frames
@dataclass
class CameraFrame:
    session: int
    seq: int
    t_capture_ns: int         # BOOTTIME
    width: int
    height: int
    rotation_deg: int         # clockwise rotation needed to display upright (CameraX convention)
    ts_source: int            # 1 = converted to BOOTTIME on the phone, 0 = unknown
    fx: float
    fy: float
    cx: float
    cy: float
    jpeg: bytes


def encode_frame(f: CameraFrame) -> bytes:
    body = FRAME_HDR.pack(FRAME_MAGIC, f.session, f.seq, f.t_capture_ns, f.width, f.height,
                          f.rotation_deg, f.ts_source, f.fx, f.fy, f.cx, f.cy, len(f.jpeg)) + f.jpeg
    return struct.pack("<I", len(body)) + body


def decode_frame_body(body: bytes) -> CameraFrame:
    (magic, session, seq, t, w, h, rot, src, fx, fy, cx, cy, n) = FRAME_HDR.unpack_from(body, 0)
    if magic != FRAME_MAGIC:
        raise ProtocolError("bad frame magic")
    jpeg = body[FRAME_HDR.size:FRAME_HDR.size + n]
    if len(jpeg) != n:
        raise ProtocolError("truncated jpeg")
    return CameraFrame(session, seq, t, w, h, rot, src, fx, fy, cx, cy, bytes(jpeg))
