package com.daredevil.sonar.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class ProtocolTest {
    @Test
    fun headerAndAudioLayout() {
        val s = ShortArray(480)
        val d = Protocol.audio(Protocol.FLAG_LIVE, 1, 2, 0L, -1L, s, 480, 2)
        assertEquals(24 + 20 + 960, d.size)
        assertEquals('D'.code.toByte(), d[0])
        assertEquals(Protocol.TYPE_AUDIO.toByte(), d[5])
    }

    @Test
    fun syncRespRoundTrip() {
        val r = Protocol.sync(Protocol.TYPE_SYNC_RESP, 0, 1, 2, longArrayOf(1L, 2L, 3L))
        assertArrayEquals(longArrayOf(1L, 2L, 3L), Protocol.parseSyncResp(r, r.size))
    }

    @Test
    fun chirpLoopIsTwoPeriods() {
        val c = ChirpConfig()
        val b = Chirp.loopBuffer(c, TxMode.ALTERNATE)
        assertEquals(2 * c.nPeriod * 2, b.size)
        assertEquals(0.toShort(), b[1])                 // up sweep: right channel silent in ALTERNATE
    }
}
