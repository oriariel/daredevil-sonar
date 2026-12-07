package com.daredevil.sonar

import android.os.SystemClock
import android.util.Log
import com.daredevil.sonar.core.Protocol
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetSocketAddress
import java.net.SocketTimeoutException
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * UDP transport: one sender thread (stamps t_send right before the datagram
 * leaves), one receiver thread (SYNC_RESP for clock sync), shared sequence
 * counter across all datagram types (the server uses it for loss accounting).
 */
class UdpLink(host: String, port: Int, private val session: Int, private val flags: Int) {
    private val socket = DatagramSocket()
    private val target = InetSocketAddress(host, port)
    private val queue = ArrayBlockingQueue<ByteArray>(512)
    private val seq = AtomicInteger(0)
    @Volatile private var running = true
    val sent = AtomicLong(0)
    val dropped = AtomicLong(0)
    @Volatile var lastRttMs: Double = Double.NaN
        private set

    private val sender = Thread({ sendLoop() }, "udp-send")
    private val receiver = Thread({ recvLoop() }, "udp-recv")

    init {
        socket.connect(target)
        socket.sendBufferSize = 1 shl 20
        socket.soTimeout = 200
        sender.priority = Thread.MAX_PRIORITY
        sender.start()
        receiver.start()
    }

    fun nextSeq(): Int = seq.getAndIncrement()

    /** Encoder receives the next sequence number and returns the datagram. */
    fun enqueue(encode: (Int) -> ByteArray) {
        val d = encode(nextSeq())
        if (!queue.offer(d)) {           // never block the audio thread: drop the oldest instead
            queue.poll()
            dropped.incrementAndGet()
            queue.offer(d)
        }
    }

    private fun sendLoop() {
        while (running) {
            val d = try { queue.poll(100, TimeUnit.MILLISECONDS) } catch (e: InterruptedException) { null } ?: continue
            Protocol.patchSendTime(d, SystemClock.elapsedRealtimeNanos())
            try {
                socket.send(DatagramPacket(d, d.size))
                sent.incrementAndGet()
            } catch (e: Exception) {
                Log.w(TAG, "send failed: ${e.message}")
            }
        }
    }

    private fun recvLoop() {
        val buf = ByteArray(256)
        while (running) {
            try {
                val p = DatagramPacket(buf, buf.size)
                socket.receive(p)
                val t4 = SystemClock.elapsedRealtimeNanos()
                val t = Protocol.parseSyncResp(p.data, p.length) ?: continue
                lastRttMs = ((t4 - t[0]) - (t[2] - t[1])) / 1e6
                // t1..t4 go back to the server, which estimates offset + drift (min-RTT filtered)
                enqueue { s -> Protocol.sync(Protocol.TYPE_SYNC_REPORT, flags, session, s, longArrayOf(t[0], t[1], t[2], t4)) }
            } catch (e: SocketTimeoutException) {
                // poll running flag
            } catch (e: Exception) {
                if (running) Log.w(TAG, "recv: ${e.message}")
            }
        }
    }

    fun sendSyncRequest() {
        val t1 = SystemClock.elapsedRealtimeNanos()
        enqueue { s -> Protocol.sync(Protocol.TYPE_SYNC_REQ, flags, session, s, longArrayOf(t1)) }
    }

    fun close() {
        running = false
        sender.join(500)
        receiver.join(500)
        socket.close()
    }

    companion object { const val TAG = "UdpLink" }
}
