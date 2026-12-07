package com.daredevil.sonar.core

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.roundToInt
import kotlin.math.sin

/** Chirp parameters; defaults equal configs/default.yaml on the server (also sent in HELLO). */
data class ChirpConfig(
    val sampleRate: Int = 48_000,
    val f0: Double = 18_000.0,
    val f1: Double = 21_500.0,
    val durationS: Double = 0.010,
    val periodS: Double = 0.040,
    val taper: Double = 0.25,
    val amplitude: Double = 0.9,
) {
    val nChirp: Int get() = (durationS * sampleRate).roundToInt()
    val nPeriod: Int get() = (periodS * sampleRate).roundToInt()
}

enum class TxMode {
    /** Up-sweep on the LEFT output channel only, down-sweep on the RIGHT only (default). */
    ALTERNATE,
    /** Both sweeps on both channels (more power, but equidistant walls become ambiguous). */
    BOTH,
}

/** Mirror of daredevil/chirp.py; tests/test_kotlin_parity.py checks sample equality with scipy. */
object Chirp {
    /** scipy.signal.windows.tukey(m, alpha, sym=True). */
    fun tukey(m: Int, alpha: Double): DoubleArray {
        val w = DoubleArray(m) { 1.0 }
        if (alpha <= 0.0 || m < 2) return w
        if (alpha >= 1.0) {
            for (k in 0 until m) w[k] = 0.5 - 0.5 * cos(2.0 * PI * k / (m - 1))
            return w
        }
        val width = floor(alpha * (m - 1) / 2.0).toInt()
        for (k in 0..width) w[k] = 0.5 * (1 + cos(PI * (-1 + 2.0 * k / alpha / (m - 1))))
        for (k in (m - width - 1) until m) w[k] = 0.5 * (1 + cos(PI * (-2.0 / alpha + 1 + 2.0 * k / alpha / (m - 1))))
        return w
    }

    /** Tukey-tapered linear FM sweep from fStart to fEnd. */
    fun sweep(c: ChirpConfig, fStart: Double, fEnd: Double): DoubleArray {
        val n = c.nChirp
        val w = tukey(n, c.taper)
        val k = (fEnd - fStart) / c.durationS
        return DoubleArray(n) { i ->
            val t = i.toDouble() / c.sampleRate
            c.amplitude * w[i] * sin(2.0 * PI * (fStart * t + 0.5 * k * t * t))
        }
    }

    /**
     * Two-period interleaved stereo int16 loop buffer for AudioTrack MODE_STATIC:
     * [up sweep, silence | down sweep, silence].  In ALTERNATE mode the up sweep
     * plays on one output channel and the down sweep on the other, so each frame
     * has a single active loudspeaker; the server detects which phone end emitted
     * from the direct-path timing, so the device's channel->speaker routing does
     * not need to be known.
     */
    fun loopBuffer(c: ChirpConfig, mode: TxMode): ShortArray {
        val up = sweep(c, c.f0, c.f1)
        val down = sweep(c, c.f1, c.f0)
        val frames = 2 * c.nPeriod
        val out = ShortArray(frames * 2)
        for (i in 0 until c.nChirp) {
            val u = toS16(up[i])
            val d = toS16(down[i])
            val a = 2 * i
            val b = 2 * (c.nPeriod + i)
            when (mode) {
                TxMode.ALTERNATE -> { out[a] = u; out[b + 1] = d }
                TxMode.BOTH -> { out[a] = u; out[a + 1] = u; out[b] = d; out[b + 1] = d }
            }
        }
        return out
    }

    fun toS16(x: Double): Short = (x * 32767.0).roundToInt().coerceIn(-32768, 32767).toShort()
}
