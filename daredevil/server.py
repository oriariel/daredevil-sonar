"""Live compute server: UDP ingest + clock sync, pipeline, recorder, visualiser hub.

Ports (defaults, see configs/default.yaml):
    UDP 9100  phone -> server audio / IMU / events / clock sync (server replies SYNC_RESP)
    TCP 8080  HTTP visualiser (http://<pc>:8080/) and WebSocket /ws
    TCP 9101  COLLECT mode only: JPEG camera frames for offline pseudo-labelling
"""
from __future__ import annotations

import asyncio
import logging
import socket
import struct
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import protocol as P
from .clock import ClockSync, server_now_ns
from .config import Config
from .dsp import DirectPathTemplate
from .pipeline import SonarPipeline
from .session import SessionRecorder
from .ws import HttpWsServer, WsClient

log = logging.getLogger("daredevil.server")
WEB_ROOT = Path(__file__).parent / "web"


class _Udp(asyncio.DatagramProtocol):
    def __init__(self, server: "SonarServer"):
        self.server = server
        self.transport = None

    def connection_made(self, transport):
        self.transport = transport
        sock = transport.get_extra_info("socket")
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.server.cfg.server.udp_rcvbuf_bytes)
        except OSError:
            pass

    def datagram_received(self, data, addr):
        # Never let a processing error escape: on Windows the Proactor UDP transport stops reading
        # after an exception in this callback, which would silently freeze the live system.
        try:
            self.server.on_datagram(data, addr, self.transport)
        except Exception:
            log.exception("error while handling a datagram from %s", addr)


class SonarServer:
    def __init__(self, cfg: Config, template: DirectPathTemplate | None = None, model_path: str | None = None,
                 record: bool | None = None):
        self.cfg = cfg
        self.clock = ClockSync()
        self.pipeline = SonarPipeline(cfg, template=template, model_path=model_path, clock=self.clock)
        self.recorder = SessionRecorder(cfg.server.sessions_dir, cfg.server.record if record is None else record)
        self.hub = HttpWsServer(WEB_ROOT, on_message=self.on_ws_message, on_connect=self.on_ws_connect,
                                max_buffer=cfg.server.ws_max_buffer_bytes)
        self.hello: dict = {}
        self.phone_addr = None
        self.session_id = None
        self.viz_ms: deque = deque(maxlen=250)
        self.last_map_push = 0.0
        self.last_state: dict | None = None
        self.phone_stats: dict = {}
        self.packet_count = 0

    # --------------------------------------------------------------- startup
    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        s = self.cfg.server
        self.udp_transport, _ = await loop.create_datagram_endpoint(lambda: _Udp(self), local_addr=(s.host, s.udp_port))
        self.http = await asyncio.start_server(self.hub.handle, s.host, s.http_port)
        self.frames = await asyncio.start_server(self._frames_client, s.host, s.frames_port)
        log.info("UDP %s:%d  visualiser http://localhost:%d/  frames TCP %d  mode=%s  calibration=%s",
                 s.host, s.udp_port, s.http_port, s.frames_port, self.pipeline.mode,
                 "yes" if self.pipeline.template is not None else "NO")
        for ip in _local_ips():
            log.info("  phone should send to  %s:%d", ip, s.udp_port)

    async def serve_forever(self) -> None:
        await self.start()
        try:
            while True:
                await asyncio.sleep(1.0)
                self.recorder.flush()
        finally:
            self.recorder.close()

    # -------------------------------------------------------------- datagrams
    def on_datagram(self, data: bytes, addr, transport) -> None:
        t_recv = server_now_ns()
        self.packet_count += 1
        try:
            pkt = P.parse(data)
        except P.ProtocolError as exc:
            log.debug("bad datagram from %s: %s", addr, exc)
            return
        h = pkt.header
        if h.session != self.session_id and h.ptype in (P.PacketType.HELLO, P.PacketType.AUDIO):
            self._new_session(h, pkt)
        self.recorder.packet(t_recv, data)
        self.phone_addr = addr
        self.pipeline.count_packet(h.seq)      # one counter for ALL datagram types
        t = h.ptype
        if t == P.PacketType.AUDIO:
            self.pipeline.on_audio(pkt, t_recv)
            for out in self.pipeline.process_available():
                self._publish(out.state)
        elif t == P.PacketType.IMU:
            self.pipeline.on_imu(pkt)
        elif t == P.PacketType.EVENT:
            self.pipeline.on_event(pkt, t_recv)
            ev = self.pipeline.events[-1]
            self.recorder.event(ev)
            self.hub.broadcast({"type": "event", **ev})
        elif t == P.PacketType.SYNC_REQ:
            t2 = t_recv
            (t1,) = pkt.times
            t3 = server_now_ns()
            transport.sendto(P.encode_sync(P.PacketType.SYNC_RESP, h.flags, h.session, h.seq, t3, (t1, t2, t3)), addr)
        elif t == P.PacketType.SYNC_REPORT:
            self.clock.add(*pkt.times)
        elif t == P.PacketType.HELLO:
            self.hello = {**pkt.payload, "flags": h.flags}
            self.hub.broadcast({"type": "hello", **self.hello})
        elif t == P.PacketType.STATS:
            self.phone_stats = pkt.payload
            self.hub.broadcast({"type": "phone_stats", **pkt.payload})

    def _new_session(self, h: P.Header, pkt) -> None:
        self.session_id = h.session
        hello = pkt.payload if isinstance(pkt, P.JsonPacket) else {}
        mode = "collect" if h.flags & P.FLAG_COLLECT else "live"
        meta = {"session": f"{h.session:08x}", "mode": mode, "hello": hello, "config": self.cfg.to_dict(),
                "feature_hash": self.cfg.feature_hash(), "pipeline_mode": self.pipeline.mode,
                "calibrated": self.pipeline.template is not None, "started_utc": time.time()}
        path = self.recorder.start(h.session, meta)
        self.pipeline.reset_session(h.session)
        self.clock.__init__()             # new phone session: forget the old clock model (same object is shared)
        log.info("new %s session %08x from phone %s -> %s", mode.upper(), h.session, hello.get("model", "?"), path)

    def _publish(self, state: dict) -> None:
        if self.viz_ms:
            state["latency"]["viz_ms"] = round(float(np.median(self.viz_ms)), 2)
        state["stats"]["ws_clients"] = len(self.hub.clients)
        state["stats"]["phone"] = self.phone_stats
        self.recorder.state(state)
        self.last_state = state
        self.hub.broadcast(state)
        now = time.monotonic()
        if now - self.last_map_push > 1.0:
            self.last_map_push = now
            self.hub.broadcast(self.pipeline.map_snapshot())

    # -------------------------------------------------------------- browser
    def on_ws_connect(self, client: WsClient) -> None:
        import json
        mb = self.cfg.server.ws_max_buffer_bytes
        client.send_text(json.dumps({"type": "welcome", "bins": self.cfg.dsp.n_bins(),
                                     "bin_m": self.cfg.dsp.range_bin_m, "mode": self.pipeline.mode}), mb)
        if self.hello:                     # late-joining browsers still learn which phone is streaming
            client.send_text(json.dumps({"type": "hello", **self.hello}), mb)

    def on_ws_message(self, client: WsClient, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "ack" and "t_server_ns" in msg and "t_render_ms" in msg:
            # render latency: server state timestamp -> browser paint (same PC clock)
            self.viz_ms.append(float(msg["t_render_ms"]) - msg["t_server_ns"] / 1e6)
        elif kind == "reset_map":
            self.pipeline.map.reset()

    # ------------------------------------------------------- COLLECT frames
    async def _frames_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        log.info("camera frame stream connected from %s (COLLECT mode)", peer)
        n = 0
        try:
            while True:
                (length,) = struct.unpack("<I", await reader.readexactly(4))
                if length > 8 * 1024 * 1024:
                    raise ValueError("frame too large")
                frame = P.decode_frame_body(await reader.readexactly(length))
                self.recorder.frame(frame)
                n += 1
        except (asyncio.IncompleteReadError, ConnectionError, ValueError, P.ProtocolError) as exc:
            log.info("camera stream closed after %d frames (%s)", n, type(exc).__name__)
        finally:
            writer.close()


def _local_ips() -> list[str]:
    ips = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))
