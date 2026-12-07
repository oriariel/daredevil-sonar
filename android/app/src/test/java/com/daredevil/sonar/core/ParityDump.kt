package com.daredevil.sonar.core

import java.io.File

/**
 * Writes reference outputs of the Kotlin core so tests/test_kotlin_parity.py can check them
 * against the Python server (chirp samples vs scipy, packets vs daredevil.protocol.parse).
 * Run: kotlinc ... ParityDump.kt Protocol.kt Chirp.kt, then `ParityDumpKt <outDir>`.
 */
fun main(args: Array<String>) {
    val out = File(args.getOrElse(0) { "parity_out" }).apply { mkdirs() }
    val c = ChirpConfig()
    File(out, "up.txt").writeText(Chirp.sweep(c, c.f0, c.f1).joinToString("\n"))
    File(out, "down.txt").writeText(Chirp.sweep(c, c.f1, c.f0).joinToString("\n"))
    File(out, "loop_alternate.txt").writeText(Chirp.loopBuffer(c, TxMode.ALTERNATE).joinToString("\n"))
    File(out, "loop_both.txt").writeText(Chirp.loopBuffer(c, TxMode.BOTH).joinToString("\n"))
    val samples = ShortArray(480) { (it - 200).toShort() }
    val audio = Protocol.audio(Protocol.FLAG_LIVE, 7, 3, 4800L, 999L, samples, 480, 2)
    Protocol.patchSendTime(audio, 123L)
    File(out, "audio.bin").writeBytes(audio)
    val imu = Protocol.imu(0, 1, 2, intArrayOf(1, 2), longArrayOf(10L, 11L), floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f), 2)
    File(out, "imu.bin").writeBytes(imu)
    File(out, "event.bin").writeBytes(Protocol.event(0, 1, 2, Protocol.EVENT_MARK, 5, 77L, "hi"))
    File(out, "hello.bin").writeBytes(Protocol.json(Protocol.TYPE_HELLO, Protocol.FLAG_COLLECT, 1, 2, "{\"a\":1}"))
    File(out, "sync.bin").writeBytes(Protocol.sync(Protocol.TYPE_SYNC_REPORT, 0, 1, 2, longArrayOf(1L, 2L, 3L, 4L)))
    File(out, "frame.bin").writeBytes(Protocol.cameraFrame(1, 2, 3L, 640, 480, 90, 1, 500f, 501f, 320f, 240f,
        byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 1, 2)))
    // a SYNC_RESP as the server would send it, parsed back by the phone
    val resp = Protocol.sync(Protocol.TYPE_SYNC_RESP, 0, 1, 2, longArrayOf(10L, 20L, 30L))
    val t = Protocol.parseSyncResp(resp, resp.size)!!
    File(out, "sync_resp_parsed.txt").writeText(t.joinToString(","))
}
