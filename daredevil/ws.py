"""Minimal HTTP static file server + RFC 6455 WebSocket broadcast hub (stdlib only).

Kept dependency-free on purpose: the compute server then needs only
numpy/scipy (+ onnxruntime for the network), which keeps the Docker image and
the Windows venv small and avoids version drift in third-party WebSocket APIs.
Only what the visualiser needs is implemented: text frames, ping/pong, close,
client->server text messages, and per-client back-pressure (a slow browser
drops frames instead of building an ever-growing queue that would add latency).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import mimetypes
import struct
from pathlib import Path
from typing import Awaitable, Callable

log = logging.getLogger("daredevil.ws")
GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")


def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1(key.encode() + GUID).digest()).decode()


def encode_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    n = len(payload)
    if n < 126:
        head = struct.pack("!BB", 0x80 | opcode, n)
    elif n < 1 << 16:
        head = struct.pack("!BBH", 0x80 | opcode, 126, n)
    else:
        head = struct.pack("!BBQ", 0x80 | opcode, 127, n)
    return head + payload


async def read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    b1, b2 = await reader.readexactly(2)
    opcode = b1 & 0x0F
    masked = b2 & 0x80
    n = b2 & 0x7F
    if n == 126:
        (n,) = struct.unpack("!H", await reader.readexactly(2))
    elif n == 127:
        (n,) = struct.unpack("!Q", await reader.readexactly(8))
    if n > 1 << 20:
        raise ValueError("frame too large")
    mask = await reader.readexactly(4) if masked else b"\0\0\0\0"
    data = bytearray(await reader.readexactly(n))
    if masked:
        for i in range(n):
            data[i] ^= mask[i % 4]
    return opcode, bytes(data)


class WsClient:
    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer
        self.dropped = 0

    def send_text(self, text: str, max_buffer: int) -> bool:
        tr = self.writer.transport
        if tr.is_closing():
            return False
        if tr.get_write_buffer_size() > max_buffer:
            self.dropped += 1
            return True
        self.writer.write(encode_frame(text.encode()))
        return True


class HttpWsServer:
    def __init__(self, web_root: Path, on_message: Callable[[WsClient, dict], Awaitable[None] | None] | None = None,
                 on_connect: Callable[[WsClient], None] | None = None, max_buffer: int = 512 * 1024):
        self.web_root = Path(web_root).resolve()
        self.clients: set[WsClient] = set()
        self.on_message = on_message
        self.on_connect = on_connect
        self.max_buffer = max_buffer

    def broadcast(self, obj: dict | str) -> None:
        text = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
        for c in list(self.clients):
            if not c.send_text(text, self.max_buffer):
                self.clients.discard(c)

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError):
            writer.close()
            return
        lines = request.decode("latin-1").split("\r\n")
        try:
            method, path, _ = lines[0].split(" ", 2)
        except ValueError:
            writer.close()
            return
        headers = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        if path.split("?")[0] == "/ws" and headers.get("upgrade", "").lower() == "websocket":
            await self._websocket(reader, writer, headers)
        else:
            await self._static(writer, method, path)

    async def _static(self, writer, method: str, path: str) -> None:
        rel = path.split("?")[0].lstrip("/") or "index.html"
        target = (self.web_root / rel).resolve()
        inside = target == self.web_root or self.web_root in target.parents
        if method not in ("GET", "HEAD") or not inside or not target.is_file():
            body = b"not found"
            writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s"
                         % (len(body), body))
        else:
            body = target.read_bytes()
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            writer.write((f"HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                          "Cache-Control: no-cache\r\nConnection: close\r\n\r\n").encode())
            if method == "GET":
                writer.write(body)
        try:
            await writer.drain()
        finally:
            writer.close()

    async def _websocket(self, reader, writer, headers) -> None:
        key = headers.get("sec-websocket-key")
        if not key:
            writer.close()
            return
        writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Accept: {accept_key(key)}\r\n\r\n").encode())
        await writer.drain()
        sock = writer.get_extra_info("socket")
        if sock is not None:
            import socket
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        client = WsClient(reader, writer)
        self.clients.add(client)
        if self.on_connect:
            self.on_connect(client)
        try:
            while True:
                op, data = await read_frame(reader)
                if op == 0x8:                                  # close
                    writer.write(encode_frame(data[:2], 0x8))
                    break
                if op == 0x9:                                  # ping
                    writer.write(encode_frame(data, 0xA))
                elif op == 0x1 and self.on_message:
                    try:
                        msg = json.loads(data.decode())
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    res = self.on_message(client, msg)
                    if asyncio.iscoroutine(res):
                        await res
        except (asyncio.IncompleteReadError, ConnectionError, ValueError):
            pass
        finally:
            self.clients.discard(client)
            writer.close()
