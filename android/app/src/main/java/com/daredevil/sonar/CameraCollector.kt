package com.daredevil.sonar

import android.content.Context
import android.graphics.Bitmap
import android.hardware.camera2.CameraCharacteristics
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Surface
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.daredevil.sonar.core.Protocol
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.net.InetSocketAddress
import java.net.Socket
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.max

/**
 * COLLECT MODE ONLY (offline data collection for self-supervised labels).
 *
 * Streams rear-camera JPEG frames with BOOTTIME timestamps and pinhole
 * intrinsics to the server over TCP, where they are stored next to the audio
 * and IMU of the same walk.  This class is never instantiated in LIVE mode,
 * and the CAMERA permission is only requested when COLLECT is selected.
 *
 * ImageAnalysis.targetRotation = ROTATION_0, so rotationDegrees always refers
 * to the device's natural (portrait) orientation; training/autolabel.py relies on it.
 */
class CameraCollector(
    private val context: Context,
    private val owner: LifecycleOwner,
    private val host: String,
    private val port: Int,
    private val session: Int,
    private val fps: Double = 8.0,
) {
    private val executor = Executors.newSingleThreadExecutor()
    private val queue = ArrayBlockingQueue<ByteArray>(16)
    @Volatile private var running = false
    private var provider: ProcessCameraProvider? = null
    private var senderThread: Thread? = null
    private var seq = 0
    private var lastNs = 0L
    @Volatile var framesSent = 0L
        private set
    @Volatile var status = "starting"
        private set
    private var intrinsics = floatArrayOf(0f, 0f, 0f, 0f)
    private var timestampRealtime = false

    fun start() {
        running = true
        senderThread = Thread({ sendLoop() }, "camera-tcp").also { it.start() }
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val p = future.get()
            provider = p
            val analysis = ImageAnalysis.Builder()
                .setTargetRotation(Surface.ROTATION_0)
                .setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(
                    ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)).build())
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(executor) { img -> onImage(img) }
            p.unbindAll()
            val camera = p.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, analysis)
            readCharacteristics(camera.cameraInfo)
            status = "camera on"
        }, ContextCompat.getMainExecutor(context))
    }

    @OptIn(markerClass = [ExperimentalCamera2Interop::class])
    private fun readCharacteristics(info: androidx.camera.core.CameraInfo) {
        val c = Camera2CameraInfo.from(info)
        timestampRealtime = c.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
            CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
        val active = c.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        val calib = c.getCameraCharacteristic(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
        if (active != null && calib != null && calib[0] > 0f) {
            // intrinsics in active-array pixels (fx, fy, cx, cy, s)
            intrinsics = floatArrayOf(calib[0], calib[1], calib[2], calib[3])
        } else if (active != null) {
            val f = c.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
            val phys = c.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            val pix = c.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
            if (f != null && phys != null && pix != null) {
                val fxPix = f / phys.width * pix.width            // focal length in pixel-array pixels
                val fyPix = f / phys.height * pix.height
                intrinsics = floatArrayOf(fxPix, fyPix, active.width() / 2f, active.height() / 2f)
            }
        }
        activeW = active?.width() ?: 0
        activeH = active?.height() ?: 0
        Log.i(TAG, "intrinsics(active array)=${intrinsics.joinToString()} active=${activeW}x$activeH realtimeTs=$timestampRealtime")
    }

    private var activeW = 0
    private var activeH = 0

    private fun onImage(img: ImageProxy) {
        try {
            val t = img.imageInfo.timestamp
            if (t - lastNs < (1e9 / fps).toLong()) return
            lastNs = t
            // camera timestamps -> BOOTTIME (REALTIME source is already BOOTTIME; otherwise uptime-based)
            val tBoot = if (timestampRealtime) t else t + (SystemClock.elapsedRealtimeNanos() - System.nanoTime())
            val w = img.width
            val h = img.height
            // scale active-array intrinsics to the analysis buffer (centre crop + scale)
            var fx = 0f; var fy = 0f; var cx = w / 2f; var cy = h / 2f
            if (activeW > 0 && intrinsics[0] > 0f) {
                val s = max(w.toFloat() / activeW, h.toFloat() / activeH)
                val offX = (activeW * s - w) / 2f
                val offY = (activeH * s - h) / 2f
                fx = intrinsics[0] * s; fy = intrinsics[1] * s
                cx = intrinsics[2] * s - offX; cy = intrinsics[3] * s - offY
            }
            val bmp: Bitmap = img.toBitmap()
            val bos = ByteArrayOutputStream(64 * 1024)
            bmp.compress(Bitmap.CompressFormat.JPEG, 85, bos)
            val frame = Protocol.cameraFrame(session, seq++, tBoot, w, h, img.imageInfo.rotationDegrees,
                1, fx, fy, cx, cy, bos.toByteArray())
            if (!queue.offer(frame)) queue.poll()
        } catch (e: Exception) {
            Log.w(TAG, "frame: ${e.message}")
        } finally {
            img.close()
        }
    }

    private fun sendLoop() {
        while (running) {
            try {
                Socket().use { s ->
                    s.connect(InetSocketAddress(host, port), 2000)
                    s.tcpNoDelay = true
                    val out = DataOutputStream(s.getOutputStream())
                    status = "streaming frames"
                    while (running) {
                        val f = queue.poll(200, TimeUnit.MILLISECONDS) ?: continue
                        out.write(f)
                        framesSent++
                    }
                }
            } catch (e: Exception) {
                status = "frame link: ${e.message}"
                Thread.sleep(1000)
            }
        }
    }

    fun stop() {
        running = false
        try { provider?.unbindAll() } catch (e: Exception) { }
        executor.shutdown()
        senderThread?.join(1000)
    }

    companion object { const val TAG = "CameraCollector" }
}
