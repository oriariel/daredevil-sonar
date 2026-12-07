"""Virtual phone: turns a simulated session into the exact UDP datagrams the
Android app sends (same protocol, packet sizes, IMU batching, events and
clock-sync handshake), either as an offline list or streamed live to a server.
"""
from __future__ import annotations

import asyncio
import random
import struct
import time
from dataclasses import dataclass

import numpy as np

from .. import protocol as P
from ..config import Config
from .scenarios import SimSession


@dataclass
class TimedPacket:
    t_send_phone: int             # phone BOOTTIME ns
    data: bytes
    net_delay_ns: int             # simulated one-way Wi-Fi delay


def session_packets(sess: SimSession, cfg: Config, session_id: int = 0xC0FFEE, flags: int = P.FLAG_LIVE,
                    capture_latency_ms: float = 6.0, wifi_ms: tuple = (2.5, 1.5), loss: float = 0.0,
                    seed: int = 0) -> list[TimedPacket]:
    rng = np.random.default_rng(seed)
    fs = cfg.audio.sample_rate
    n_pp = cfg.audio.frames_per_packet
    out: list[TimedPacket] = []
    seq = 0

    def delay() -> int:
        return int(max(0.3, rng.normal(*wifi_ms) if rng.random() > 0.03 else rng.uniform(10, 40)) * 1e6)

    hello = {"device": "virtual-phone", "model": "SIM", "android": 0, "sample_rate": fs, "channels": 2,
             "frames_per_packet": n_pp, "audio_source": "SIM", "tx_mode": "alternate",
             "chirp": {"f0": cfg.chirp.f0_hz, "f1": cfg.chirp.f1_hz, "duration": cfg.chirp.duration_s,
                       "period": cfg.chirp.period_s}, "mode": "live" if flags & P.FLAG_LIVE else "collect"}
    t0 = sess.phone_ns(0.0)
    out.append(TimedPacket(t0, P.encode_json(P.PacketType.HELLO, flags, session_id, seq, t0, hello), delay()))
    seq += 1
    n = sess.audio.shape[0]
    for i in range(0, n - n_pp + 1, n_pp):
        cap = sess.phone_ns(i / fs)
        t_send = cap + int((n_pp / fs) * 1e9 + capture_latency_ms * 1e6 * (0.7 + 0.6 * rng.random()))
        if loss and rng.random() < loss:
            seq += 1
            continue
        out.append(TimedPacket(t_send, P.encode_audio(flags, session_id, seq, t_send, i, cap,
                                                      sess.audio[i:i + n_pp]), delay()))
        seq += 1
    imu = sess.imu
    t_imu = imu["t"]
    batch = 0.02
    tb = 0.0
    while tb < t_imu[-1]:
        sel = (t_imu >= tb) & (t_imu < tb + batch)
        if sel.any():
            ts = np.concatenate([[sess.phone_ns(t) for t in t_imu[sel]], [sess.phone_ns(t) + 1000 for t in t_imu[sel]]])
            sensor = np.concatenate([np.full(sel.sum(), P.SensorType.ACCEL), np.full(sel.sum(), P.SensorType.GYRO)])
            xyz = np.concatenate([imu["accel"][sel], imu["gyro"][sel]])
            t_send = sess.phone_ns(tb + batch) + int(1e6)
            out.append(TimedPacket(t_send, P.encode_imu(flags, session_id, seq, t_send, sensor, ts, xyz), delay()))
            seq += 1
        tb += batch
    for (t, code, value) in sess.events:
        tn = sess.phone_ns(t)
        out.append(TimedPacket(tn, P.encode_event(flags, session_id, seq, tn, code, value, tn), delay()))
        seq += 1
    # Like the real app, number datagrams in SEND order (one counter for all types), then
    # deliver them in ARRIVAL order (Wi-Fi delay can re-order them).
    out.sort(key=lambda p: p.t_send_phone)
    for i, tp in enumerate(out):
        tp.data = tp.data[:12] + struct.pack("<I", i) + tp.data[16:]
    out.sort(key=lambda p: p.t_send_phone + p.net_delay_ns)
    return out


class _SyncClient(asyncio.DatagramProtocol):
    def __init__(self, phone_clock, on_report):
        self.phone_clock = phone_clock
        self.on_report = on_report
        self.transport = None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        try:
            pkt = P.parse(data)
        except P.ProtocolError:
            return
        if pkt.header.ptype == P.PacketType.SYNC_RESP:
            t1, t2, t3 = pkt.times
            self.on_report(t1, t2, t3, self.phone_clock())


async def stream_live(sess: SimSession, cfg: Config, host: str, port: int, speed: float = 1.0,  # noqa: C901
                      loop_forever: bool = False, clock_offset_s: float = 1234.5, drift_ppm: float = 20.0) -> None:
    """Stream a simulated session to a running server in (scaled) real time."""
    loop = asyncio.get_running_loop()
    perf0 = time.perf_counter_ns()
    session_id = random.randint(1, 2 ** 31)

    def phone_clock() -> int:
        el = time.perf_counter_ns() - perf0
        return int(clock_offset_s * 1e9 + el * (1 + drift_ppm * 1e-6))

    seq = [10 ** 6]

    def send_report(t1, t2, t3, t4):
        seq[0] += 1
        transport.sendto(P.encode_sync(P.PacketType.SYNC_REPORT, P.FLAG_LIVE, session_id, seq[0], t4,
                                       (t1, t2, t3, t4)), (host, port))

    transport, _ = await loop.create_datagram_endpoint(lambda: _SyncClient(phone_clock, send_report),
                                                       remote_addr=None, local_addr=("0.0.0.0", 0))
    try:
        while True:
            pkts = session_packets(sess, cfg, session_id=session_id)
            base_sim = pkts[0].t_send_phone
            base_real = time.perf_counter_ns()
            shift = phone_clock() - base_sim          # one constant shift keeps sample timing coherent
            next_sync = 0.0
            for tp in pkts:
                target = base_real + (tp.t_send_phone - base_sim) / speed
                now = time.perf_counter_ns()
                if target > now:
                    await asyncio.sleep((target - now) / 1e9)
                # Re-stamp all phone times onto the live phone clock so that clock sync and
                # latency accounting behave exactly as with a real device.
                data = _restamp(tp.data, shift)
                transport.sendto(data, (host, port))
                if time.perf_counter() >= next_sync:
                    seq[0] += 1
                    t1 = phone_clock()
                    transport.sendto(P.encode_sync(P.PacketType.SYNC_REQ, P.FLAG_LIVE, session_id, seq[0], t1,
                                                   (t1,)), (host, port))
                    next_sync = time.perf_counter() + 0.25
            if not loop_forever:
                break
            session_id = random.randint(1, 2 ** 31)
    finally:
        transport.close()


def _restamp(data: bytes, shift_ns: int) -> bytes:
    """Shift every phone timestamp inside a datagram by `shift_ns`."""
    pkt = P.parse(data)
    h = pkt.header
    t_send = h.t_send_ns + shift_ns
    if isinstance(pkt, P.AudioPacket):
        cap = pkt.capture_ns + shift_ns if pkt.capture_ns >= 0 else -1
        return P.encode_audio(h.flags, h.session, h.seq, t_send, pkt.first_frame, cap, pkt.samples)
    if isinstance(pkt, P.ImuPacket):
        return P.encode_imu(h.flags, h.session, h.seq, t_send, pkt.sensor, pkt.t_ns + shift_ns, pkt.xyz)
    if isinstance(pkt, P.EventPacket):
        return P.encode_event(h.flags, h.session, h.seq, t_send, pkt.code, pkt.value, pkt.t_ns + shift_ns, pkt.text)
    if isinstance(pkt, P.JsonPacket):
        return P.encode_json(h.ptype, h.flags, h.session, h.seq, t_send, pkt.payload)
    return data
