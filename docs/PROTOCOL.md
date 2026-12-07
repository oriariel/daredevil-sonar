# Wire protocol (phone <-> compute server)

Implemented in `daredevil/protocol.py` (server) and `android/.../core/Protocol.kt` (phone);
`tests/test_kotlin_parity.py` compiles the Kotlin encoder and parses its output with the Python decoder.

All integers are **little-endian**. Phone timestamps are **CLOCK_BOOTTIME nanoseconds**
(`SystemClock.elapsedRealtimeNanos()`), the same base for audio, IMU, events and camera frames.

## UDP datagram header (24 bytes, port 9100)

| Offset | Type | Field |
|---|---|---|
| 0 | 4 bytes | magic `DDVL` |
| 4 | u8 | protocol version (1) |
| 5 | u8 | packet type |
| 6 | u16 | flags: bit0 LIVE (camera off), bit1 COLLECT (camera on, offline labels) |
| 8 | u32 | session id (random per START) |
| 12 | u32 | sequence number, one counter for all datagram types (loss accounting) |
| 16 | i64 | `t_send`, stamped by the sender thread immediately before `send()` |

## Packet types

| Type | Name | Direction | Payload |
|---|---|---|---|
| 1 | HELLO | phone -> server | UTF-8 JSON: device, Android version, sample rate, channels, actual and requested audio source, frames per packet, `tx_mode`, chirp parameters, `mode` (live/collect) |
| 2 | AUDIO | phone -> server | `u64 first_frame`, `i64 capture_ns` (BOOTTIME of the first sample, -1 if unknown), `u16 n_frames`, `u8 channels`, `u8 format` (1 = s16), then interleaved int16 samples. Default 240 frames x 2 ch = 1004-byte datagram |
| 3 | IMU | phone -> server | `u16 n`, 2 pad bytes, then n x {`u8 sensor` (1 accel, 2 gyro), 3 pad, `i64 t_ns`, `f32 x, y, z`} (Android device axes, m/s^2 and rad/s; accelerometer includes gravity) |
| 4 | EVENT | phone -> server | `u16 code` (1 MARK, 2 START, 3 STOP, 4 TEST_LABEL, 5 NOTE), `i32 value`, `i64 t_ns`, optional UTF-8 text |
| 5 | SYNC_REQ | phone -> server | `i64 t1` (phone send time) |
| 6 | SYNC_RESP | server -> phone | `i64 t1, t2, t3` (t2 = server receive, t3 = server send; server epoch ns) |
| 7 | SYNC_REPORT | phone -> server | `i64 t1, t2, t3, t4` (t4 = phone receive). Server: offset = ((t2-t1)+(t3-t4))/2, RTT = (t4-t1)-(t3-t2); a line offset(t) is fitted through the lowest-RTT 30 % of the last 120 exchanges (handles crystal drift) |
| 8 | STATS | phone -> server | UTF-8 JSON, 1 Hz: frames read, short reads, UDP sent/dropped, IMU samples, RTT, capture lag, camera status |

## COLLECT-mode camera frames (TCP port 9101)

Stream of `u32 length` + body; body = 50-byte header + JPEG:

`4s "DDVF" | u32 session | u32 seq | i64 t_capture_ns (BOOTTIME) | u16 width | u16 height | i16 rotation_deg | u8 ts_source | 3 pad | f32 fx, fy, cx, cy | u32 jpeg_len | jpeg bytes`

`rotation_deg` is CameraX `rotationDegrees` with `targetRotation = ROTATION_0` (rotate the buffer clockwise by
this angle to obtain the device's natural portrait orientation). Intrinsics are in buffer pixels.

## Server -> browser (WebSocket `/ws` on TCP 8080)

JSON messages: `welcome`, `hello`, `event`, `phone_stats`, `map` (1 Hz) and `state` (every chirp frame),
which contains fused outputs, network outputs, profiles, CFAR peaks, detections, IMU summary, pose,
`latency` (per-stage ms) and `stats`. The browser answers with `{"type":"ack","t_server_ns",
"t_render_ms"}` after painting, which the server turns into `viz_ms`; this is valid when the browser
runs on the server PC (same clock).
