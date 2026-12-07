package com.daredevil.sonar

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTimestamp
import android.media.AudioTrack
import android.media.MediaRecorder
import android.os.Process
import android.util.Log
import com.daredevil.sonar.core.Chirp
import com.daredevil.sonar.core.ChirpConfig
import com.daredevil.sonar.core.TxMode

/**
 * Ultrasonic transceiver.
 *
 * TX: a two-period stereo buffer played by AudioTrack in MODE_STATIC with an
 * infinite loop -> sample-exact 40 ms chirp period with no app thread and no
 * underruns.  Playback and capture share the codec clock, so the chirp
 * repetition stays locked to the capture samples; the server finds the chirp
 * phase from the direct speaker->mic path in the recording itself.
 *
 * RX: AudioRecord, 48 kHz stereo int16, audio source UNPROCESSED when the
 * device supports it (no AGC / noise suppression / echo cancellation, which
 * would remove exactly the echoes we need).  Each read of `framesPerPacket`
 * frames is time-stamped with AudioRecord.getTimestamp(TIMEBASE_BOOTTIME),
 * which maps frame positions to the moment the samples were captured at the ADC.
 */
class AudioIO(
    private val context: Context,
    private val chirp: ChirpConfig,
    private val txMode: TxMode,
    private val requestedSource: String,
    private val framesPerPacket: Int,
    private val onAudio: (firstFrame: Long, captureNs: Long, samples: ShortArray, n: Int) -> Unit,
) {
    private var track: AudioTrack? = null
    private var record: AudioRecord? = null
    private var thread: Thread? = null
    @Volatile private var running = false
    var actualSource: String = "?"
        private set
    var channels = 0
        private set
    var sampleRate = 0
        private set
    @Volatile var framesRead = 0L
        private set
    @Volatile var shortReads = 0L
        private set
    @Volatile var lastCaptureLatencyMs = Double.NaN
        private set

    private fun sourceId(name: String): Int = when (name) {
        "UNPROCESSED" -> MediaRecorder.AudioSource.UNPROCESSED
        "VOICE_RECOGNITION" -> MediaRecorder.AudioSource.VOICE_RECOGNITION
        "CAMCORDER" -> MediaRecorder.AudioSource.CAMCORDER
        else -> MediaRecorder.AudioSource.MIC
    }

    @SuppressLint("MissingPermission")    // RECORD_AUDIO is checked by MainActivity before start()
    fun start() {
        val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        var src = requestedSource
        if (src == "UNPROCESSED" &&
            am.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED) != "true") {
            Log.w(TAG, "UNPROCESSED not supported, falling back to VOICE_RECOGNITION")
            src = "VOICE_RECOGNITION"
        }
        val fs = chirp.sampleRate
        val inFmt = AudioFormat.Builder().setSampleRate(fs).setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setChannelMask(AudioFormat.CHANNEL_IN_STEREO).build()
        val minBuf = AudioRecord.getMinBufferSize(fs, AudioFormat.CHANNEL_IN_STEREO, AudioFormat.ENCODING_PCM_16BIT)
        val rec = AudioRecord.Builder().setAudioSource(sourceId(src)).setAudioFormat(inFmt)
            .setBufferSizeInBytes(maxOf(minBuf * 2, fs * 4 / 10)).build()
        record = rec                         // assigned first so stop() releases it even if a check fails
        check(rec.state == AudioRecord.STATE_INITIALIZED) { "AudioRecord init failed for source $src" }
        actualSource = src
        channels = rec.channelCount
        sampleRate = rec.sampleRate
        check(channels == 2) { "stereo capture not available (got $channels channel(s))" }

        // ---- transmitter: static looping chirp buffer
        val buf = Chirp.loopBuffer(chirp, txMode)
        val outFmt = AudioFormat.Builder().setSampleRate(fs).setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO).build()
        val attrs = AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_UNKNOWN).build()
        val tr = AudioTrack.Builder().setAudioAttributes(attrs).setAudioFormat(outFmt)
            .setTransferMode(AudioTrack.MODE_STATIC).setBufferSizeInBytes(buf.size * 2).build()
        val written = tr.write(buf, 0, buf.size)
        check(written == buf.size) { "AudioTrack static write failed: $written" }
        tr.setLoopPoints(0, buf.size / 2, -1)
        tr.setVolume(1.0f)
        track = tr

        running = true
        rec.startRecording()
        tr.play()
        thread = Thread({ captureLoop(rec) }, "audio-capture").also { it.start() }
    }

    private fun captureLoop(rec: AudioRecord) {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
        val n = framesPerPacket * 2
        val ts = AudioTimestamp()
        var tsValid = false
        var lastTsQuery = 0L
        while (running) {
            val samples = ShortArray(n)
            var got = 0
            while (got < n && running) {
                val r = rec.read(samples, got, n - got, AudioRecord.READ_BLOCKING)
                if (r < 0) { Log.e(TAG, "read error $r"); running = false; break }
                if (r < n - got) shortReads++
                got += r
            }
            if (got < n) break
            val first = framesRead
            framesRead += framesPerPacket
            // refresh the frame-position <-> BOOTTIME mapping a few times per second
            if (first - lastTsQuery >= sampleRate / 4 || !tsValid) {
                tsValid = rec.getTimestamp(ts, AudioTimestamp.TIMEBASE_BOOTTIME) == AudioRecord.SUCCESS
                lastTsQuery = first
            }
            val captureNs = if (tsValid) ts.nanoTime + ((first - ts.framePosition) * 1_000_000_000L) / sampleRate else -1L
            if (captureNs > 0) {
                val endNs = captureNs + framesPerPacket * 1_000_000_000L / sampleRate
                lastCaptureLatencyMs = (android.os.SystemClock.elapsedRealtimeNanos() - endNs) / 1e6
            }
            onAudio(first, captureNs, samples, n)
        }
    }

    fun stop() {
        running = false
        thread?.join(500)
        try { track?.stop() } catch (e: IllegalStateException) { }
        track?.release()
        try { record?.stop() } catch (e: IllegalStateException) { }
        record?.release()
        track = null
        record = null
    }

    companion object { const val TAG = "AudioIO" }
}
