package com.daredevil.sonar

import android.content.Context
import android.net.wifi.WifiManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import androidx.lifecycle.LifecycleOwner
import com.daredevil.sonar.core.ChirpConfig
import com.daredevil.sonar.core.Protocol
import com.daredevil.sonar.core.TxMode
import org.json.JSONObject
import kotlin.random.Random

data class EngineSettings(
    val host: String,
    val port: Int,
    val framesPort: Int,
    val audioSource: String,          // UNPROCESSED | VOICE_RECOGNITION | CAMCORDER | MIC
    val txMode: TxMode,
    val collect: Boolean,             // false = LIVE (camera never touched), true = COLLECT (camera labels)
    val framesPerPacket: Int = 240,
    val chirp: ChirpConfig = ChirpConfig(),
)

/** Wires audio, IMU, clock sync, events and (COLLECT only) camera to the UDP/TCP links. */
class SonarEngine(private val context: Context, private val owner: LifecycleOwner, val settings: EngineSettings) {
    val session: Int = Random.nextInt(1, Int.MAX_VALUE)
    private val flags = if (settings.collect) Protocol.FLAG_COLLECT else Protocol.FLAG_LIVE
    private lateinit var link: UdpLink
    private lateinit var audio: AudioIO
    private lateinit var imu: ImuStreamer
    private var camera: CameraCollector? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private val main = Handler(Looper.getMainLooper())
    private var marks = 0
    @Volatile var running = false
        private set

    fun start() {
        link = UdpLink(settings.host, settings.port, session, flags)
        audio = AudioIO(context, settings.chirp, settings.txMode, settings.audioSource, settings.framesPerPacket) { first, cap, s, n ->
            link.enqueue { seq -> Protocol.audio(flags, session, seq, first, cap, s, n, 2) }
        }
        imu = ImuStreamer(context) { sensor, t, xyz, n ->
            link.enqueue { seq -> Protocol.imu(flags, session, seq, sensor, t, xyz, n) }
        }
        val wm = context.applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
        // low-latency Wi-Fi lock: disables power-save beacon skipping (tens of ms of jitter otherwise)
        wifiLock = wm.createWifiLock(WifiManager.WIFI_MODE_FULL_LOW_LATENCY, "daredevil").also { it.acquire() }
        audio.start()
        imu.start()
        sendHello()
        event(Protocol.EVENT_START, 0)
        if (settings.collect) {
            camera = CameraCollector(context, owner, settings.host, settings.framesPort, session).also { it.start() }
        }
        running = true
        main.post(syncTask)
        main.postDelayed(statsTask, 1000)
    }

    private fun sendHello() {
        val c = settings.chirp
        val hello = JSONObject()
            .put("device", "${Build.MANUFACTURER} ${Build.MODEL}").put("model", Build.MODEL)
            .put("android", Build.VERSION.SDK_INT).put("app", "1.0")
            .put("sample_rate", audio.sampleRate).put("channels", audio.channels)
            .put("audio_source", audio.actualSource).put("requested_source", settings.audioSource)
            .put("frames_per_packet", settings.framesPerPacket).put("tx_mode", settings.txMode.name.lowercase())
            .put("mode", if (settings.collect) "collect" else "live")
            .put("chirp", JSONObject().put("f0", c.f0).put("f1", c.f1).put("duration", c.durationS)
                .put("period", c.periodS).put("taper", c.taper).put("amplitude", c.amplitude))
            .put("imu_available", imu.available).put("timebase", "BOOTTIME")
        val payload = hello.toString()
        link.enqueue { seq -> Protocol.json(Protocol.TYPE_HELLO, flags, session, seq, payload) }
    }

    private val syncTask = object : Runnable {
        override fun run() {
            if (!running) return
            link.sendSyncRequest()
            main.postDelayed(this, 250)
        }
    }

    private val statsTask = object : Runnable {
        override fun run() {
            if (!running) return
            val s = JSONObject().put("frames_read", audio.framesRead).put("short_reads", audio.shortReads)
                .put("udp_sent", link.sent.get()).put("udp_dropped", link.dropped.get())
                .put("imu_samples", imu.samples).put("rtt_ms", link.lastRttMs)
                .put("capture_latency_ms", audio.lastCaptureLatencyMs)
                .put("camera_frames", camera?.framesSent ?: 0).put("camera_status", camera?.status ?: "off")
            val payload = s.toString()
            link.enqueue { seq -> Protocol.json(Protocol.TYPE_STATS, flags, session, seq, payload) }
            main.postDelayed(this, 1000)
        }
    }

    fun event(code: Int, value: Int, text: String = "") {
        if (!::link.isInitialized) return
        val t = SystemClock.elapsedRealtimeNanos()
        link.enqueue { seq -> Protocol.event(flags, session, seq, code, value, t, text) }
    }

    fun mark(): Int {
        marks += 1
        event(Protocol.EVENT_MARK, marks)
        return marks
    }

    fun status(): String {
        if (!running) return "stopped"
        return "session %08x  %s  src=%s  ch=%d  fs=%d\nsent=%d dropped=%d  rtt=%.1f ms  capture lag=%.1f ms\nimu=%d  marks=%d  %s".format(
            session, if (settings.collect) "COLLECT" else "LIVE", audio.actualSource, audio.channels, audio.sampleRate,
            link.sent.get(), link.dropped.get(), link.lastRttMs, audio.lastCaptureLatencyMs, imu.samples, marks,
            camera?.status ?: "camera off")
    }

    /** Safe to call after a partially failed start(). */
    fun stop() {
        running = false
        main.removeCallbacksAndMessages(null)
        event(Protocol.EVENT_STOP, 0)
        camera?.stop()
        camera = null
        if (::imu.isInitialized) imu.stop()
        if (::audio.isInitialized) audio.stop()
        if (::link.isInitialized) {
            Thread.sleep(100)                 // let STOP leave the queue
            link.close()
        }
        wifiLock?.let { if (it.isHeld) it.release() }
        wifiLock = null
    }
}
