package com.daredevil.sonar

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import com.daredevil.sonar.core.Protocol
import kotlin.math.abs

/**
 * 6-axis IMU (accelerometer incl. gravity + gyroscope) at 200 Hz, batched
 * every 20 ms.  Timestamps are converted to CLOCK_BOOTTIME: most devices
 * already stamp SensorEvent.timestamp in that base; if the first events are
 * more than 0.5 s away from elapsedRealtimeNanos (some devices use uptime),
 * a constant correction is applied.
 */
class ImuStreamer(context: Context, private val onBatch: (IntArray, LongArray, FloatArray, Int) -> Unit) :
    SensorEventListener {
    private val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val accel: Sensor? = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val gyro: Sensor? = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val thread = HandlerThread("imu")
    private lateinit var handler: Handler
    private val cap = 64
    private val sensor = IntArray(cap)
    private val tNs = LongArray(cap)
    private val xyz = FloatArray(cap * 3)
    private var n = 0
    private var correction: Long? = null
    @Volatile var samples = 0L
        private set
    val available: Boolean get() = accel != null && gyro != null

    fun start() {
        thread.start()
        handler = Handler(thread.looper)
        sm.registerListener(this, accel, 5000, handler)      // 5000 us = 200 Hz
        sm.registerListener(this, gyro, 5000, handler)
        handler.postDelayed(flusher, 20)
    }

    private val flusher = object : Runnable {
        override fun run() {
            flush()
            handler.postDelayed(this, 20)
        }
    }

    override fun onSensorChanged(e: SensorEvent) {
        val now = SystemClock.elapsedRealtimeNanos()
        val corr = correction ?: (if (abs(now - e.timestamp) > 500_000_000L) now - e.timestamp else 0L).also { correction = it }
        if (n == cap) flush()
        sensor[n] = if (e.sensor.type == Sensor.TYPE_ACCELEROMETER) Protocol.SENSOR_ACCEL else Protocol.SENSOR_GYRO
        tNs[n] = e.timestamp + corr
        xyz[3 * n] = e.values[0]; xyz[3 * n + 1] = e.values[1]; xyz[3 * n + 2] = e.values[2]
        n++
        samples++
    }

    private fun flush() {
        if (n == 0) return
        onBatch(sensor.copyOf(n), tNs.copyOf(n), xyz.copyOf(3 * n), n)
        n = 0
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    fun stop() {
        sm.unregisterListener(this)
        if (::handler.isInitialized) handler.removeCallbacksAndMessages(null)
        thread.quitSafely()
    }
}
