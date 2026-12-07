package com.daredevil.sonar.core

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Binary wire protocol, byte-for-byte identical to daredevil/protocol.py
 * (little-endian; 24-byte header on every UDP datagram):
 *
 *   magic "DDVL" | version u8 | type u8 | flags u16 | session u32 | seq u32 | t_send i64 (BOOTTIME ns)
 *
 * The send time is patched into the header immediately before the datagram
 * leaves the socket ([patchSendTime]) so the server can measure network latency.
 */
object Protocol {
    const val VERSION: Int = 1
    const val HEADER_SIZE = 24
    const val SEND_TIME_OFFSET = 16

    const val TYPE_HELLO = 1
    const val TYPE_AUDIO = 2
    const val TYPE_IMU = 3
    const val TYPE_EVENT = 4
    const val TYPE_SYNC_REQ = 5
    const val TYPE_SYNC_RESP = 6
    const val TYPE_SYNC_REPORT = 7
    const val TYPE_STATS = 8

    const val FLAG_LIVE = 0x1
    const val FLAG_COLLECT = 0x2

    const val SENSOR_ACCEL = 1
    const val SENSOR_GYRO = 2

    const val EVENT_MARK = 1
    const val EVENT_START = 2
    const val EVENT_STOP = 3
    const val EVENT_TEST_LABEL = 4
    const val EVENT_NOTE = 5

    private const val SAMPLE_FMT_S16 = 1
    private val MAGIC = byteArrayOf('D'.code.toByte(), 'D'.code.toByte(), 'V'.code.toByte(), 'L'.code.toByte())
    private val FRAME_MAGIC = byteArrayOf('D'.code.toByte(), 'D'.code.toByte(), 'V'.code.toByte(), 'F'.code.toByte())

    private fun header(buf: ByteBuffer, type: Int, flags: Int, session: Int, seq: Int, tSend: Long) {
        buf.put(MAGIC)
        buf.put(VERSION.toByte())
        buf.put(type.toByte())
        buf.putShort(flags.toShort())
        buf.putInt(session)
        buf.putInt(seq)
        buf.putLong(tSend)
    }

    private fun alloc(n: Int): ByteBuffer = ByteBuffer.allocate(n).order(ByteOrder.LITTLE_ENDIAN)

    /** Interleaved int16 audio: [frames * channels]. */
    fun audio(flags: Int, session: Int, seq: Int, firstFrame: Long, captureNs: Long,
              samples: ShortArray, nSamples: Int, channels: Int): ByteArray {
        val frames = nSamples / channels
        val b = alloc(HEADER_SIZE + 20 + nSamples * 2)
        header(b, TYPE_AUDIO, flags, session, seq, 0L)
        b.putLong(firstFrame)
        b.putLong(captureNs)
        b.putShort(frames.toShort())
        b.put(channels.toByte())
        b.put(SAMPLE_FMT_S16.toByte())
        for (i in 0 until nSamples) b.putShort(samples[i])
        return b.array()
    }

    /** IMU batch; each sample: sensor u8, 3 pad bytes, t i64, x/y/z f32 (24 bytes). */
    fun imu(flags: Int, session: Int, seq: Int, sensor: IntArray, tNs: LongArray, xyz: FloatArray, n: Int): ByteArray {
        val b = alloc(HEADER_SIZE + 4 + n * 24)
        header(b, TYPE_IMU, flags, session, seq, 0L)
        b.putShort(n.toShort())
        b.putShort(0)
        for (i in 0 until n) {
            b.put(sensor[i].toByte())
            b.put(0); b.put(0); b.put(0)
            b.putLong(tNs[i])
            b.putFloat(xyz[3 * i]); b.putFloat(xyz[3 * i + 1]); b.putFloat(xyz[3 * i + 2])
        }
        return b.array()
    }

    fun event(flags: Int, session: Int, seq: Int, code: Int, value: Int, tNs: Long, text: String = ""): ByteArray {
        val t = text.toByteArray(Charsets.UTF_8)
        val b = alloc(HEADER_SIZE + 14 + t.size)
        header(b, TYPE_EVENT, flags, session, seq, 0L)
        b.putShort(code.toShort())
        b.putInt(value)
        b.putLong(tNs)
        b.put(t)
        return b.array()
    }

    fun json(type: Int, flags: Int, session: Int, seq: Int, payload: String): ByteArray {
        val p = payload.toByteArray(Charsets.UTF_8)
        val b = alloc(HEADER_SIZE + p.size)
        header(b, type, flags, session, seq, 0L)
        b.put(p)
        return b.array()
    }

    fun sync(type: Int, flags: Int, session: Int, seq: Int, times: LongArray): ByteArray {
        val b = alloc(HEADER_SIZE + 8 * times.size)
        header(b, type, flags, session, seq, 0L)
        for (t in times) b.putLong(t)
        return b.array()
    }

    /** Stamp the send time (phone BOOTTIME ns) into an encoded datagram. */
    fun patchSendTime(datagram: ByteArray, tSendNs: Long) {
        ByteBuffer.wrap(datagram).order(ByteOrder.LITTLE_ENDIAN).putLong(SEND_TIME_OFFSET, tSendNs)
    }

    /** Parsed SYNC_RESP: (t1, t2, t3) or null. */
    fun parseSyncResp(data: ByteArray, length: Int): LongArray? {
        if (length < HEADER_SIZE + 24) return null
        val b = ByteBuffer.wrap(data, 0, length).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until 4) if (b.get(i) != MAGIC[i]) return null
        if (b.get(4).toInt() != VERSION || b.get(5).toInt() != TYPE_SYNC_RESP) return null
        return longArrayOf(b.getLong(HEADER_SIZE), b.getLong(HEADER_SIZE + 8), b.getLong(HEADER_SIZE + 16))
    }

    const val FRAME_HEADER_SIZE = 50

    /** COLLECT-mode camera frame for the TCP stream: u32 length prefix + 50-byte header + JPEG. */
    fun cameraFrame(session: Int, seq: Int, tCaptureNs: Long, width: Int, height: Int, rotationDeg: Int,
                    tsSource: Int, fx: Float, fy: Float, cx: Float, cy: Float, jpeg: ByteArray): ByteArray {
        val bodyLen = FRAME_HEADER_SIZE + jpeg.size
        val b = alloc(4 + bodyLen)
        b.putInt(bodyLen)
        b.put(FRAME_MAGIC)
        b.putInt(session)
        b.putInt(seq)
        b.putLong(tCaptureNs)
        b.putShort(width.toShort())
        b.putShort(height.toShort())
        b.putShort(rotationDeg.toShort())
        b.put(tsSource.toByte())
        b.put(0); b.put(0); b.put(0)
        b.putFloat(fx); b.putFloat(fy); b.putFloat(cx); b.putFloat(cy)
        b.putInt(jpeg.size)
        b.put(jpeg)
        return b.array()
    }
}
