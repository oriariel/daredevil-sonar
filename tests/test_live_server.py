"""Live transport test: real UDP sockets, clock sync, WebSocket broadcast, HTTP static files."""
import asyncio
import base64
import json
import os
import struct

import numpy as np

from daredevil.server import SonarServer
from daredevil.ws import read_frame


async def _run(cfg, template, sim_device):
    from daredevil.sim.phone import stream_live
    from daredevil.sim.scenarios import make_scenario, render_session
    c = cfg.copy()
    c.server.udp_port, c.server.http_port, c.server.frames_port = 0, 0, 0
    srv = SonarServer(c, template=template, record=False)
    loop = asyncio.get_running_loop()
    from daredevil.server import _Udp
    udp, _ = await loop.create_datagram_endpoint(lambda: _Udp(srv), local_addr=("127.0.0.1", 0))
    http = await asyncio.start_server(srv.hub.handle, "127.0.0.1", 0)
    udp_port = udp.get_extra_info("sockname")[1]
    http_port = http.sockets[0].getsockname()[1]
    # static page
    r, w = await asyncio.open_connection("127.0.0.1", http_port)
    w.write(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
    page = await r.read()
    assert b"200 OK" in page and b"Daredevil" in page
    w.close()
    r, w = await asyncio.open_connection("127.0.0.1", http_port)
    w.write(b"GET /../../etc/passwd HTTP/1.1\r\nHost: x\r\n\r\n")
    assert b"404" in await r.read()
    w.close()
    # websocket
    r, w = await asyncio.open_connection("127.0.0.1", http_port)
    key = base64.b64encode(os.urandom(16)).decode()
    w.write(f"GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
    assert b"101" in await r.readuntil(b"\r\n\r\n")
    sess = render_session(make_scenario("corridor_walk", c, 0), c, 0, device=sim_device)
    sess.audio = sess.audio[: 48000 * 5]
    sess.imu = {k: v[: 200 * 5] for k, v in sess.imu.items()}
    phone = asyncio.create_task(stream_live(sess, c, "127.0.0.1", udp_port))
    states = []
    while len(states) < 80:
        op, data = await asyncio.wait_for(read_frame(r), 10)
        m = json.loads(data)
        if m["type"] == "state":
            states.append(m)
            payload = json.dumps({"type": "ack", "t_server_ns": m["t_server_ns"],
                                  "t_render_ms": m["t_server_ns"] / 1e6 + 1.0}).encode()
            mask = os.urandom(4)
            w.write(struct.pack("!BB", 0x81, 0x80 | 126) + struct.pack("!H", len(payload)) + mask
                    + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
    phone.cancel()
    w.close()
    udp.close()
    http.close()
    return states


def test_live_udp_ws(cfg, template, sim_device):
    states = asyncio.run(_run(cfg, template, sim_device))
    last = states[-1]
    assert last["stats"]["clock_valid"]
    lat = [s["latency"] for s in states[40:]]
    assert all("network_ms" in x and "echo_to_state_ms" in x for x in lat)
    assert np.median([x["network_ms"] for x in lat]) < 20
    assert any("viz_ms" in x for x in lat)
    assert sum(s["valid"] for s in states[10:]) >= 0.9 * len(states[10:])
    assert last["fused"]["d_left"] is not None
