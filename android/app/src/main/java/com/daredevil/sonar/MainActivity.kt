package com.daredevil.sonar

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.media.AudioManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import com.daredevil.sonar.core.Protocol
import com.daredevil.sonar.core.TxMode

/**
 * Single-screen controller.  Hold the phone in LANDSCAPE, screen toward you,
 * top edge to the LEFT, rear camera (taped over) pointing forward, at chest
 * height.  Volume-Up = MARK (ground-truth segment boundary) so the operator
 * does not have to look at the screen while walking.
 */
class MainActivity : ComponentActivity() {
    private var engine: SonarEngine? = null
    private val ui = Handler(Looper.getMainLooper())
    private lateinit var host: EditText
    private lateinit var port: EditText
    private lateinit var source: Spinner
    private lateinit var tx: Spinner
    private lateinit var mode: Spinner
    private lateinit var test: Spinner
    private lateinit var startBtn: Button
    private lateinit var markBtn: Button
    private lateinit var banner: TextView
    private lateinit var status: TextView

    private val permissionLauncher = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { res ->
        if (res.values.all { it }) startEngine() else status.text = "permission denied: ${res.filterValues { !it }.keys}"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val prefs = getSharedPreferences("daredevil", Context.MODE_PRIVATE)
        val col = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(32, 24, 32, 24) }
        fun label(t: String) = TextView(this).apply { text = t; setTextColor(Color.LTGRAY) }
        fun spinner(items: List<String>, sel: String?): Spinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, items)
            setSelection(maxOf(0, items.indexOf(sel)))
        }
        banner = TextView(this).apply { textSize = 18f; setTypeface(null, Typeface.BOLD); setPadding(16, 16, 16, 16) }
        host = EditText(this).apply { setText(prefs.getString("host", "192.168.1.100")); hint = "PC IP address" }
        port = EditText(this).apply { setText(prefs.getInt("port", 9100).toString()); inputType = InputType.TYPE_CLASS_NUMBER }
        source = spinner(listOf("UNPROCESSED", "VOICE_RECOGNITION", "CAMCORDER", "MIC"), prefs.getString("source", "UNPROCESSED"))
        tx = spinner(listOf("ALTERNATE", "BOTH"), prefs.getString("tx", "ALTERNATE"))
        mode = spinner(listOf("LIVE (camera OFF)", "COLLECT (camera ON, offline labels only)"), null)
        test = spinner(listOf("no test label", "Test 1 corridor", "Test 2 door/doorway", "Test 3 dynamic obstacle"), null)
        startBtn = Button(this).apply { text = "START"; textSize = 22f; setOnClickListener { toggle() } }
        markBtn = Button(this).apply {
            text = "MARK  (or Volume-Up)"; textSize = 20f; isEnabled = false
            setOnClickListener { doMark() }
        }
        val vol = Button(this).apply {
            text = "Set media volume to max"
            setOnClickListener {
                val am = getSystemService(Context.AUDIO_SERVICE) as AudioManager
                am.setStreamVolume(AudioManager.STREAM_MUSIC, am.getStreamMaxVolume(AudioManager.STREAM_MUSIC), 0)
            }
        }
        status = TextView(this).apply { typeface = Typeface.MONOSPACE; setTextColor(Color.WHITE); setPadding(0, 16, 0, 0) }
        listOf(banner, label("Server (PC) IP"), host, label("UDP port"), port, label("Microphone source"), source,
            label("Transmit mode"), tx, label("Mode"), mode, label("Test label (shown in the visualiser)"), test,
            startBtn, markBtn, vol, status).forEach { col.addView(it) }
        mode.onItemSelectedListener = SimpleSelect { updateBanner() }
        test.onItemSelectedListener = SimpleSelect { pos -> engine?.event(Protocol.EVENT_TEST_LABEL, pos) }
        setContentView(ScrollView(this).apply { setBackgroundColor(Color.rgb(20, 20, 20)); addView(col) })
        updateBanner()
        ui.post(object : Runnable {
            override fun run() {
                engine?.let { status.text = it.status() }
                ui.postDelayed(this, 500)
            }
        })
    }

    private fun collect() = mode.selectedItemPosition == 1

    private fun updateBanner() {
        if (collect()) {
            banner.text = "COLLECT MODE - CAMERA ACTIVE\nfor offline training labels only, never for evaluation"
            banner.setBackgroundColor(Color.rgb(160, 90, 0))
        } else {
            banner.text = "LIVE SONAR - CAMERA DISABLED\n(tape over the lenses; ultrasonic + IMU only)"
            banner.setBackgroundColor(Color.rgb(20, 110, 40))
        }
        banner.setTextColor(Color.WHITE)
    }

    private fun toggle() {
        if (engine?.running == true) {
            engine?.stop()
            engine = null
            startBtn.text = "START"
            markBtn.isEnabled = false
            setControlsEnabled(true)
            return
        }
        val need = mutableListOf(Manifest.permission.RECORD_AUDIO)
        if (collect()) need += Manifest.permission.CAMERA            // camera permission ONLY for COLLECT
        val missing = need.filter { ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED }
        if (missing.isEmpty()) startEngine() else permissionLauncher.launch(missing.toTypedArray())
    }

    private fun startEngine() {
        val p = port.text.toString().toIntOrNull() ?: 9100
        getSharedPreferences("daredevil", Context.MODE_PRIVATE).edit()
            .putString("host", host.text.toString().trim()).putInt("port", p)
            .putString("source", source.selectedItem as String).putString("tx", tx.selectedItem as String).apply()
        val s = EngineSettings(host = host.text.toString().trim(), port = p, framesPort = 9101,
            audioSource = source.selectedItem as String, txMode = TxMode.valueOf(tx.selectedItem as String),
            collect = collect())
        val e = SonarEngine(this, this, s)
        startBtn.isEnabled = false
        status.text = "starting..."
        // Socket setup (possible DNS lookup) and audio device opening must not run on the UI thread.
        Thread({
            try {
                e.start()
                ui.post {
                    engine = e
                    if (test.selectedItemPosition > 0) e.event(Protocol.EVENT_TEST_LABEL, test.selectedItemPosition)
                    startBtn.text = "STOP"
                    startBtn.isEnabled = true
                    markBtn.isEnabled = true
                    setControlsEnabled(false)
                }
            } catch (ex: Exception) {
                e.stop()
                ui.post {
                    status.text = "start failed: ${ex.message}"
                    startBtn.isEnabled = true
                }
            }
        }, "engine-start").start()
    }

    private fun setControlsEnabled(on: Boolean) {
        listOf<View>(host, port, source, tx, mode).forEach { it.isEnabled = on }
    }

    private fun doMark() {
        val n = engine?.mark() ?: return
        markBtn.text = "MARK #$n  (or Volume-Up)"
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP && engine?.running == true) {
            if (event?.repeatCount == 0) doMark()
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    override fun onStop() {
        super.onStop()
        // The sonar only runs while the app is visible (foreground microphone + camera rules).
        engine?.stop()
        engine = null
        startBtn.text = "START"
        markBtn.isEnabled = false
        setControlsEnabled(true)
    }
}

private class SimpleSelect(val f: (Int) -> Unit) : android.widget.AdapterView.OnItemSelectedListener {
    override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) = f(position)
    override fun onNothingSelected(parent: android.widget.AdapterView<*>?) {}
}
