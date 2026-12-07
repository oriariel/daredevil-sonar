# Daredevil Sonar: real-time acoustic-inertial wall and obstacle perception with a blindfolded phone

A Samsung Galaxy S26 with taped-over cameras becomes a bat-like sonar. It plays inaudible-to-most
18-21.5 kHz chirps from its two loudspeakers and streams raw stereo 48 kHz microphone audio plus
200 Hz accelerometer/gyroscope data over Wi-Fi to a Windows PC. The PC does all the signal
processing, neural inference and Kalman fusion. It estimates the distance to the left and right
walls, the corridor width and the clearance ahead, and shows them live in a browser-based 3D sonar
visualiser with a full latency audit.

| Component | Where | State in this repository |
|---|---|---|
| Android client (Kotlin) | `android/` | Complete. Built with Android Studio and run on a Galaxy S26 (SM-S942B) for all field tests; packet/chirp **byte parity** with the server verified. |
| Compute server (Python) | `daredevil/` | Complete and tested (44 automated tests incl. real UDP/WebSocket runs). |
| Neural estimator | `training/model.py`, `daredevil/neural.py` | Runtime path tested end-to-end in ONNX Runtime; **model not yet trained** (the camera COLLECT walks were not recorded). The server falls back to the classical estimator until a model is supplied. |
| Offline auto-labelling + training | `training/` | Complete; geometry and dataset code tested; PyTorch / Depth-Anything steps not executed here. |
| Visualiser | `daredevil/web/` | Complete; screenshot below from a simulated live run. |
| Acceptance tests 1-3 | `daredevil/evaluate.py`, `docs/TEST_PROCEDURES.md` | Validated in simulation and run in the field on the S26 (see [Field results](#field-results-galaxy-s26-nov-2026)). 3-minute video: [Video.mp4](Video.mp4). |

Contents: [How it works](#how-it-works) · [Quick start (Windows)](#quick-start-windows) ·
[Visualiser](#visualiser) · [**Test 4: system performance report**](#test-4-system-performance-report) ·
[Simulation results](#simulation-results-tests-1-3) · [Field results](#field-results-galaxy-s26-nov-2026) ·
[Testing](#testing) · [Limitations](#limitations-and-what-was-not-verified) · [Troubleshooting](#troubleshooting)

Further documents: [docs/TEST_PROCEDURES.md](docs/TEST_PROCEDURES.md) (field procedures + video shot list) ·
[docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) (inferred requirements for the empty §4A-4C + traceability) ·
[docs/PROTOCOL.md](docs/PROTOCOL.md) · [training/README.md](training/README.md)

---

## How it works

```mermaid
flowchart LR
  subgraph Phone["Galaxy S26 - LIVE mode, cameras taped"]
    TX["AudioTrack MODE_STATIC loop<br/>up-sweep: speaker A · down-sweep: speaker B<br/>every 40 ms"] -.air.-> RX
    RX["AudioRecord CAMCORDER (S26)<br/>48 kHz stereo, BOOTTIME stamps"]
    IMU["Accel + gyro 200 Hz"]
    EV["MARK / Volume-Up"]
  end
  RX & IMU & EV -->|"UDP 9100, 5 ms packets<br/>+ clock sync"| ING
  subgraph PC["Windows PC - compute server"]
    ING["Ring buffer<br/>jitter buffer"] --> SYNC["Direct-path lock<br/>frame slicing"]
    SYNC --> MF["15 kHz HPF + matched filter<br/>direct-path / self-clutter cancel<br/>range profiles (2 mics)"]
    MF --> NN["DaredevilNet (ONNX)<br/>range U-Net + IMU FiLM"]
    MF --> CL["Classical: CFAR +<br/>two-mic image-source classifier"]
    IMUP["IMU: gravity, steps,<br/>speed, yaw rate"] --> FUS
    NN & CL --> FUS["Lateral EKF (y, W, ψ)<br/>front multi-target tracker<br/>clutter map, Doppler fix"]
    FUS --> OUT["state @ 25 Hz + latency audit"]
  end
  OUT -->|WebSocket| VIZ["Browser: Three.js 3D view,<br/>A-scan, B-scan, wall map"]
```

**Self-synchronising sonar.** Android gives no sample-accurate link between playback and
capture, but both run on the same codec clock. So the **direct path** (speaker -> microphone,
~1 cm) inside each recorded frame serves as time zero. Every echo's range is measured relative to
it: `range = (direct-path length + c·Δt) / 2`.

**Telling left from right with two microphones.** In landscape the two microphones sit at the two
ends of the phone's long axis, which points across the corridor. By the image-source method, a wall
on the left reaches the left-end microphone `b/2` (7 cm) of range *earlier* than the right-end one, a
right wall the opposite, and broadside reflectors (front, floor, ceiling, your torso) arrive equally.
The inter-microphone range difference therefore classifies every echo pair
(`daredevil/geometry.py`, `daredevil/classical.py`).

**Alternating emitters.** With both speakers emitting, two equidistant walls produce a symmetric
echo pair indistinguishable from a reflector straight ahead. (I found this in simulation: centred
walking lost about 60% of wall detections.) The app therefore puts the up-sweep on one output
channel and the down-sweep on the other. Each frame has a single emitter, each wall gets a facing
speaker every 80 ms, and the server **detects which end emitted** from the 17-sample direct-path
delay between the microphones. That makes it independent of the S26's (rotation-dependent)
channel-to-speaker routing.

**Acoustic-inertial fusion.** The IMU supplies gravity (which phone end is left), walking speed
(step detection + Weinberg step length) and yaw rate. These drive the lateral EKF state
`[lateral offset y, corridor width W, heading ψ]` and the frontal tracker's motion model. Motion is
also what separates real obstacles (range shrinks at walking speed) from clutter that moves with
you (torso, floor, ceiling: constant range while walking).

**Learning.** DaredevilNet sees 8 stacked frames (320 ms) of both microphones' echo and motion
profiles plus IMU features. It outputs, per target (left wall, right wall, front), a probability
distribution over 160 range bins plus an "absent" class. That gives presence, distance and a
calibrated uncertainty, which becomes the Kalman measurement noise. It is pre-trained on simulation
and fine-tuned on your own walks, labelled offline by Depth Anything V2 with gravity levelling and
floor-plane scale correction.

## Repository layout

```
daredevil/            compute server (python -m daredevil ...)
  chirp.py dsp.py       chirp design, ring buffer, sync, matched filter, CIR profiles
  calibration.py        direct-path template, channel mapping, self-clutter, stereo sanity
  classical.py          CFAR + two-microphone image-source estimator
  neural.py             feature definition shared with training + ONNX runtime + decoding
  imu.py fusion.py      IMU processing, lateral EKF, front tracker, clutter map, wall map
  pipeline.py           per-frame orchestration + latency instrumentation
  server.py ws.py       UDP ingest, clock sync, HTTP/WebSocket hub, recorder
  session.py            recording / replay;  evaluate.py: Tests 1-4 metrics
  sim/                  acoustic + IMU simulator, virtual phone
  web/                  visualiser (index.html, app.js, style.css)
android/              Kotlin client (Android Studio / Gradle project)
training/             autolabel.py, geometry_from_depth.py, build_dataset.py, make_sim_data.py, model.py, train.py
tests/                pytest suite (DSP, fusion, live sockets, neural runtime, Kotlin parity, acceptance in sim)
tools/                onnx_proxy.py (latency proxy), sim_acceptance.py, vendor_three.py
configs/default.yaml  every tunable (documented in daredevil/config.py)
docs/                 requirements traceability, protocol, field test procedures, figures
```

## Quick start (Windows)

### 1. Server (native, recommended for the latency-audited demo)

```powershell
# Python 3.11 from python.org (tick "Add to PATH")
cd daredevil-sonar
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest -q                       # ~1 minute, should be all green
# once, in an ADMIN PowerShell: opens UDP 9100, TCP 8080, TCP 9101 on Private networks
powershell -ExecutionPolicy Bypass -File scripts\windows_firewall.ps1
python tools\vendor_three.py              # optional: local copy of Three.js (3D view works offline)
python -m daredevil serve                 # prints the IP the phone must use
```
Open **http://localhost:8080/**. Without a phone you can see the whole system run on simulated
walks: in a second terminal run `python -m daredevil sim-phone --scenario corridor_walk --loop` (also
`door_approach`, `doorway_pass`, `dynamic_obstacle`, `board_approach`).

Conda alternative: `conda env create -f environment.yml && conda activate daredevil`.

### 1b. Server in Docker (Docker Desktop, WSL2 backend)

```powershell
docker compose up --build        # ports 9100/udp, 8080, 9101; sessions/, calibration/, models/ mounted
```
The container prints its *internal* IP; give the phone your **Windows** Wi-Fi IP instead. Docker
Desktop forwards UDP through a user-space proxy (extra latency and jitter), so for the latency report
run natively. If the visualiser's `clock` pill stays "no sync" under Docker, run natively too.

### 2. Phone app

1. Install Android Studio, open the `android/` folder, let it sync (AGP 8.7.3, Kotlin 2.0.21,
   compileSdk 35, minSdk 29). Command-line alternative: `cd android && .\gradlew.bat assembleDebug`.
2. On the S26: Settings → About phone → Software information → tap *Build number* 7× → Developer
   options → USB debugging on. Connect USB, Run ▶ (or `.\gradlew.bat installDebug`).
3. In the app, enter the PC's IP. Set source **CAMCORDER** (on the S26 `UNPROCESSED` is not offered and `VOICE_RECOGNITION` returns identical channels), TX **ALTERNATE**, mode **LIVE**. Press
   *Set media volume to max*, then **START**. The visualiser should show `lock ≥ 40 dB`, `rate 25 Hz`,
   `tx left_end/right_end`.

### 3. Calibrate, test, train

Follow [docs/TEST_PROCEDURES.md](docs/TEST_PROCEDURES.md) §0 (≈10 min: geometry, channel map,
direct-path calibration, step length), then Tests 1-4. Train the network with
[training/README.md](training/README.md) and run `python -m daredevil serve --model models/s26/model.onnx`.

## Visualiser

![Visualiser during a simulated door approach](docs/img/visualizer_door_approach.png)

*Simulated door approach streamed over real UDP. Wall tiles show 1.00 / 1.01 m with uncertainty; FRONT
counts down (2.29 m, closing 0.80 m/s, time to contact 2.9 s); the A-scan shows both microphones'
echo profiles with CFAR peaks and the fused distance markers; the B-scan shows the door's echo line
descending over time. In this sandbox the 3D panel shows its offline fallback message because the
environment has no internet access for the Three.js CDN; run `tools/vendor_three.py` once on your PC.*

---

## Test 4: system performance report

**Summary (Galaxy S26 + Windows laptop, measured Nov 27-30, 2026).** *Latency:* echo to screen
**56 ms** median (40 ms to the fused state + 16 ms browser paint; 76 ms p95), chirp emission to screen
**90 ms**, 25 updates/s; the largest software term is the phone's audio buffering (26 ms), the server
computes ~10 ms per 40 ms frame. *Calibration:* chirp, direct-path cancellation and cross-device
assumptions are listed below, followed by what the S26 actually required (CAMCORDER capture, a
+5.2 cm range offset, recalibration per grip/mount, level-based emitter detection). *Retrospective:*
side walls work hand-held (Test 1: ~7 cm MAE); obstacles straight ahead are the weak point (Tests 2-3:
late, intermittent detection) because the phone's speakers radiate toward the user and the user's own
body echoes back; the failure-mode table and the improvement list below give mechanisms and fixes.

### Latency breakdown (acoustic-to-radar audit)

Every frame carries its own audit (`state.latency`, also in `estimates.csv`). The visualiser shows it
live, and `python -m daredevil evaluate latency <session>` prints the table below for any recorded
session. Definitions:

* **Acoustic integration window**: chirp emission (direct path) to the last sample needed for the
  farthest range bin = chirp 10 ms + round trip to 4 m 23.2 ms + 0.7 ms margin. This is set by
  physics and the 4 m processing range, not by software.
* **Audio frame buffering**: phone, from the ADC capture time of the frame's newest sample (AudioRecord
  BOOTTIME timestamp) to the UDP send of the packet containing it. Includes the 5 ms packetisation and
  the device's capture buffer.
* **Network**: UDP send (phone clock) to arrival (PC clock), corrected by the drift-fitted clock-sync
  offset.
* **Server queue**: arrival to processing start. Normally ~0.1 ms; up to 30 ms when the jitter buffer
  waits for a re-ordered packet.
* **Matched filter/FFT**: high-pass, analytic matched filter (2 channels), direct-path cancellation,
  CLEAN, range profiles, motion profiles.
* **Neural inference / filter update / visualiser**: ONNX Runtime call; classical estimator, EKF,
  tracker, map; server timestamp to the browser's paint acknowledgement.

| Stage | Design budget | **Measured in development** (2-core Xeon 2.1 GHz VM; replay of simulated sessions and live loopback runs) | **Field measurement** (Galaxy S26 + Windows laptop, home Wi-Fi; 21 sessions, 7,791 frames, Nov 30) |
|---|---|---|---|
| Acoustic integration window | 34 ms (physics) | **33.9 ms** (deterministic) | **33.9 ms** p50 / 34.1 p95 |
| Audio frame buffering (phone) | 5 ms packet + device buffer | *not measurable without the phone* (the simulator assumes 8.4 ms) | **25.8 ms** p50 / 33.4 p95 |
| Network transport (Wi-Fi) | 2-10 ms | 0.8 ms p50 / 1.3 ms p95 over **loopback** (not Wi-Fi) | **3.8 ms** p50 / 11.8 p95 (home Wi-Fi) |
| Server queue | < 1 ms | 0.07-0.10 ms p50 (p95 grows when packets are re-ordered) | **0.08 ms** p50 / 0.37 p95 |
| Matched filter / FFT + DP cancel + profiles | < 5 ms | **3.0 ms p50 / 3.8-4.3 ms p95** | **8.8 ms** p50 / 19.4 p95 (user's Windows laptop) |
| Neural inference | < 2 ms | **0.89 ms p50 / 1.07 ms p95**, ONNX Runtime CPU, random-weight replica of the exact DaredevilNet graph (`tools/onnx_proxy.py`) | not run (no model trained on S26 data; classical estimator) |
| Classical estimator | < 1 ms | 0.41-0.57 ms p50 | **0.46 ms** p50 / 1.58 p95 |
| Filter update (EKF + tracker + map) | < 1 ms | 0.32-0.43 ms p50 / ≤ 0.57 ms p95 | **0.36 ms** p50 / 1.38 p95 |
| Visualiser (WebSocket → paint) | ≤ 1 display frame | 14 ms p50 in *headless Chromium with software WebGL* | **15.6 ms** p50 / 16.5 p95 (Chrome, display-frame bound) |
| **Echo (last sample) → fused state** | | 14 ms p50 / 30 ms p95 in a live loopback run (incl. simulated 8 ms phone buffering) | **40.2 ms** p50 / 59.7 p95 |

**Measured end-to-end (Galaxy S26 + Windows laptop, 21 sessions, 7,791 frames, Nov 30):** echo to screen **56 ms p50** (fused state 40 ms + paint 16 ms; p95 76 ms); chirp emission to screen **90 ms p50** (74 ms to the fused state + paint), at 25 Hz. Reproduce with `python -m daredevil evaluate latency sessions/<session>`.

**Measured vs. the pre-measurement estimate.** The estimate (below) was 20-50 ms echo-to-screen; the field value is 56 ms. The two terms that exceeded it: the S26's audio capture buffering (26 ms vs 8-20 assumed; Android `CAMCORDER` capture, not the low-latency `UNPROCESSED` path, which this phone does not offer) and the matched filter on the laptop (8.7 ms vs 3 ms on the development VM; Windows timer/scheduling and a busier CPU). Wi-Fi (3.9 ms) and the estimator/filters (< 1 ms) were within budget. The next reductions would be AAudio/MMAP capture on the phone and an early near-range output.

The pre-measurement estimate, kept for comparison:

*Expected end-to-end on the real setup* (estimate made before the phone was available): echo to screen ≈ phone
buffering 8-20 ms + Wi-Fi 2-6 ms + server 4-6 ms + paint ≤ 17 ms ≈ **20-50 ms**. Chirp emission to
screen adds the 34 ms acoustic window, about 55-85 ms, at a 25 Hz update rate. The server's compute
is about 5 ms of each 40 ms frame (12% of one core), leaving large headroom.

### Acoustic and hardware calibration assumptions

**Chirp design** (`configs/default.yaml → chirp`, identical in `Chirp.kt`, parity-tested):

| Parameter | Value | Reason |
|---|---|---|
| Band | 18.0 → 21.5 kHz (up), 21.5 → 18.0 kHz (down) | assignment; above most adults' hearing, below the 48 kHz Nyquist and the ADC anti-alias roll-off |
| Bandwidth B | 3.5 kHz | nominal range resolution c/2B = **4.9 cm** |
| Sweep duration T | 10 ms (480 samples) | time-bandwidth 35 → ~15 dB pulse-compression gain; short enough to limit Doppler smearing and self-masking |
| Repetition | 40 ms (25 Hz), alternating up/down sweeps | unambiguous range 6.9 m; up/down cross-correlation −12.4 dB suppresses late reverberation aliasing |
| TX taper | Tukey α = 0.25 | removes audible on/off clicks (spectral splatter below 15 kHz < 0.1% of energy, tested) |
| RX weighting | Hann-weighted analytic template | peak sidelobe **−27.3 dB** (vs −13.8 dB unweighted); −6 dB main lobe 9.7 cm |
| Processed range | 0-4 m in 160 × 2.5 cm bins | Test geometry; keeps the acoustic window at 34 ms |
| Speed of sound | 331.3·√(1+T/273.15), T = 22 °C → 344.4 m/s | set `temperature_c` (1 % per 6 °C) |
| Range-Doppler coupling | ±4.5 cm at 0.8 m/s closing, opposite sign for up/down sweeps | corrected in the front tracker from the closing speed |

**Speaker-to-microphone direct-path leakage cancellation** (strongest signal, 40-60 dB above wall
echoes, with sidelobes and chassis ringing that would mask anything closer than ~0.5 m):

1. *Calibration* (`daredevil calibrate direct-path`): 6 s in walking posture in an open area. The
   aligned, phase-normalised matched-filter outputs are coherently averaged per polarity and channel.
   A **short-support impulse response** (≤ 0.30 m) is then fitted by least squares against the known
   compressed-pulse shape. This keeps the leakage, chassis ringing and their sidelobes, but **cannot
   absorb real echoes** present during calibration (an earlier full-window version baked in the floor
   and the torso and caused artifacts; found and fixed in simulation).
2. *Runtime*: per frame and channel, the template is shifted to the measured direct-path position
   (FFT sub-sample shift), scaled by a complex least-squares gain on the direct-path core, subtracted,
   followed by CLEAN of any residual within 0.10 m and blanking below 0.10 m.
3. *Self-clutter*: calibration also records the persistent broadside echo of your own torso (0.42 m in
   simulation). It is excluded from starting frontal tracks; a real object may still take it over
   if it was watched approaching and is closing slowly (stopping at a door).

Result in simulation: direct-path residual **−63 to −67 dB** with the template vs −44 dB with CLEAN
alone; mean level in the 0.1-0.3 m zone drops from ~31 dB to ~4 dB above the floor. The visualiser
shows the achieved suppression live (`DP supp.` pill).

**Hardware assumptions to verify on your S26** (I don't have the device's acoustic specifications
and didn't guess them):

* The two stereo capture channels are the **top-edge and bottom-edge microphones**. The server checks
  this (pseudo-stereo detector) and the 17-sample inter-microphone direct-path delay must appear
  (`tx left_end/right_end` pill). If the channels turn out identical, switch the source to CAMCORDER.
* Each end has a loudspeaker near its microphone (bottom speaker + earpiece speaker): set
  `speaker_mic_offset_m` (default 12 mm) and **measure** `mic_baseline_m` (default 0.145 m).
* Media output reaches both speakers and the codec passes 21.5 kHz. The `lock` (direct-path
  quality) and `DP supp.` pills confirm this.
* Which channel is the top microphone (`calibrate channels`); which end points left comes from
  gravity at runtime.

**What the real Galaxy S26 (SM-S942B) showed** (field sessions, phone fixed on a stand at 1.20 m):

* `UNPROCESSED` capture is not offered; `VOICE_RECOGNITION` returned identical channels
  (pseudo-stereo); `CAMCORDER` gives true stereo. In ALTERNATE mode each sweep comes from one end,
  but the far microphone hears the bottom-end speaker 24-29 dB below the near one, so its direct-path
  peak is noise (7.7-sample lag jitter) and lag-only emitter detection called the down-sweep "both",
  and after the phone was re-seated, "left_end". With no right-end frames the wall tracker never
  started ("no wall" on both sides). Fixes: the emitting end is decided by direct-path **level**
  first (≥ 10 dB contrast), the far microphone's lag is set geometrically ((b − 2e)/c behind the
  near one) when it is ≥ 24 dB down, and the wall tracker can start from one wall and add the other
  when it shows a consistent echo.
* The direct-path template depends on how the phone is held: a template taken in the hand left a
  phantom at 0.15-0.25 m when the phone sat in a clamp (`DP supp.` −21 dB on one end); recalibrating
  in the clamp gave −37/−36 dB and removed it. **Calibrate in the exact mounting/grip used for tests.**
* All echoes read **~5 cm long** (+4.5 and +5.9 cm on two walls at 1.00 / 1.60 m); stored as
  `range_offset_m` via `calibrate range-offset`. Likely cause: structure-borne sound through the
  chassis reaches the far microphone before the airborne direct path, so time zero is early.
* A side wall 1 m away was heard **only** by the microphone at the emitting end (the far port is
  shadowed, ≥ 8 dB quieter), so the two-microphone pairing missed it and the louder **wall-ceiling
  corner** (√(D² + h²)) was reported instead (1.77 m for a 1.00 m wall). The estimator now accepts
  single-microphone echoes on the emitting side and removes candidates at a nearer wall's floor or
  ceiling corner (also when the tracker would re-anchor onto the corner of the wall it holds), and
  ignores one-microphone echoes at exactly the floor/ceiling range; a tracker that settled on a
  corner falls back to the nearer wall it belongs to. Results (all fixes, template recalibrated in the
  clamp): tape 1.00 / 1.60 m → 1.007 / 1.608 m on the recording used to fit the range offset and
  **1.014 / 1.606 m on a second 34 s recording**; tape 0.40 / 2.16 m → **0.452 / 2.166 m** (the
  0.40 m wall reads 5 cm long). After the phone was re-seated in the clamp without recalibrating, a
  mount echo at 0.19 m was reported as the left wall: **recalibrate after every re-mount.**
* **Hand-held**, the fingers, palm and forearm echo 0.1-0.25 m from the phone ends (16-18 dB) and
  move with the grip, so the direct-path template cannot cancel them; they were reported as walls at
  ~0.2 m. Side walls are now only accepted beyond `classical.side_min_range_m` = 0.30 m (Test 1
  lanes keep the phone ≥ 0.45 m from a wall). Limitation: a wall closer than 30 cm is not reported.
* Two hand-held sessions never locked: the bottom speaker's down-sweep reached the microphones
  ~10 dB below the earpiece's up-sweep, and acquisition demanded both halves of the direct-path pair
  be within 6 dB of the overall strongest arrival. Each half is now compared with the strongest
  *sharp* (compressed-pulse) arrival of its own sweep direction; the broad leak of the opposite sweep
  through each matched filter is excluded, which a plain relaxation did not do (it locked with the
  sweep directions swapped on 3 of 10 recorded sessions). All 10 field sessions now lock correctly.
* Test 1 in a 1.03-1.16 m home corridor (left lane 40 cm from the wall): the left wall sits at the
  edge of the hand-echo zone. When its echo merged with the grip echoes the tracker re-anchored on a
  far echo (~1.7 m). The tracker now never jumps outward from a wall near the hand zone, and
  elsewhere only on 90 % support over 8 frames. Same recording: left MAE 47.8 -> 5.9 cm.

**Cross-device generalisation considerations**

* Geometry (`mic_baseline_m`, `speaker_mic_offset_m`), channel mapping and the direct-path template
  are per-device calibrations stored outside the code (`calibration/`). The emitting end is
  auto-detected, so channel routing never needs configuring.
* All features are **canonicalised** to [left-end mic, right-end mic] using gravity, and training uses
  left/right mirror augmentation. The network therefore learns physics, not "the bottom mic of a
  Samsung".
* Speaker/mic frequency response near 20 kHz varies widely (some phones roll off sharply above
  20 kHz). The matched filter tolerates tilt (the simulator models a 6 dB roll-off), but a device with
  a hard 20 kHz cut-off would lose a third of the bandwidth (resolution drops to ~7 cm). Check the
  `lock` pill and the A-scan.
* OS audio paths differ (UNPROCESSED support, fake stereo, vendor effects such as Dolby Atmos). The
  app reports the actual source in HELLO and the server flags pseudo-stereo.
* A network trained on S26 data is device-specific in its fine details. Plan 10-15 minutes of COLLECT
  data per new device model and fine-tune (`--init`); the simulator pre-training is device-agnostic.
* Timestamp bases (audio BOOTTIME, sensor event base, camera REALTIME vs uptime) are normalised on the
  phone with explicit checks.

### Retrospective analysis: known physical failure modes

| Failure mode | Mechanism | Symptom | Mitigation now / proposed improvement |
|---|---|---|---|
| **Soft, sound-absorbing surfaces** (curtains, padded walls, clothes racks) vs hard drywall | Reflection coefficient falls from ~0.9 to ~0.3 or less at 20 kHz (−10 dB or worse); fabric also scatters diffusely | Wall dropouts, the EKF coasts, `d_left` goes stale (shown as `--`) | Presence/uncertainty heads plus EKF coasting; the simulator randomises soft walls (ρ = 0.3) for pre-training. *Improve:* longer/coded chirps for SNR, temporal integration, learned material cues from training data |
| **Specular reflection at steep angles** | A flat wall returns energy only near normal incidence. The phone sees the perpendicular foot of each side wall but not a wall ahead at a grazing angle | Walking diagonally toward a wall: frontal warning comes late. Corridor ends seen at an angle are missed | Tracker uses IMU heading. Labels define "front" with the same grazing-angle rule. *Improve:* ensemble angle coverage by rotating the phone (hand sweep), three-mic array |
| **Clothing and hand-grip noise** | Rustle and finger friction are broadband with ultrasonic content; covering a mic port or speaker kills it | Noise floor rises, false CFAR peaks, lock quality drops | 15 kHz high-pass, matched filtering, CFAR, warnings for weak direct path. *Improve:* grip guide (a 3D-printed handle or selfie-stick mount), port-occlusion detection from the direct-path amplitude |
| **Floor and ceiling "blind bands"** | Strong broadside echoes at the phone height (~1.25 m) and ceiling distance (~1.35 m) | A weak reflector (a person) at 1.2-1.75 m is masked. In simulation a person was only detected at ~0.9 m (≈0.7 s after entering the path); a flat board was detected at 2.4 m | Geometric clutter prediction, Doppler-aware tracking. *Improve:* range-Doppler processing across frames (moving targets separate from static clutter), elevation discrimination with a third mic, the trained network |
| **Equidistant walls** | Symmetric two-mic echo pattern (with both speakers) | Walls ambiguous when centred | Solved by alternating emitters (default) and the EKF; `TX BOTH` remains available but is not recommended |
| **The user's own torso and hands** | Broadside reflector 0.2-0.5 m behind the phone (depends on the grip), fingers/palm 0.1-0.25 m from the ends, moving with breathing and arm sway | **Field (S26):** false "obstacle 0.21 m" alarm; side walls read at ~0.2 m; a 58 cm wall hidden for 14 s in a 1 m corridor | Side and frontal echoes closer than 0.30 m ignored; static-while-walking rule. Calibration's self-clutter search found nothing hand-held (echo in only 14-38 % of frames). *Improve:* chest/stick mount; adaptive self-clutter tracking; the trained network |
| **Speakers radiate toward the user** (field finding) | With the screen toward the user the earpiece fires backward and the bottom speaker sideways; little energy goes ahead | **Field (S26):** doors and a shelf seen late or intermittently (Tests 2-3) while side walls work (Test 1) | Option `screen_faces_user: false` to hold the phone screen-forward (not yet measured). *Improve:* external forward-facing speaker, or a mount that turns the phone |
| **Door frames, lintel and corridor corners** | Dihedral corners are strong retro-reflectors off the walking path | Brief frontal alerts when approaching an open doorway | Bearing-from-motion (off-axis) rejection, near-field "must be measured" rule. *Improve:* the network (labels mark these as clear) |
| **Multipath / flutter echoes** | Second-order reflections between parallel walls, floor-ceiling | Ghost echoes at W and H | Nearest-echo logic for walls, clutter learning. *Improve:* image-source consistency checks |
| **Doppler** | ±4.5 cm range bias at walking speed, alternating sign | Range jitter on approaching targets | Explicit correction in the tracker |
| **Wi-Fi jitter / loss** | Power save, congestion, re-ordering | Latency spikes, invalid frames | Low-latency Wi-Fi lock, 5 ms packets, jitter buffer, loss accounting, latency guard (drops frames rather than queueing). *Improve:* dedicated 5 GHz hotspot from the PC |
| **Temperature / air** | Speed of sound (0.17%/°C), absorption 0.3-0.6 dB/m at 20 kHz (humidity-dependent) | Small scale error; shorter maximum range in dry air | `temperature_c` setting |
| **Audibility and safety** | Some young people and most dogs and cats hear 18-21 kHz; phones at full volume | Discomfort | Tukey taper (no clicks). Keep the phone away from ears and pets, and stop if anyone reports discomfort |

**Improvements with more development time** (in priority order): (1) collect 1-2 hours of labelled
S26 walks and train and fine-tune the network (the classical baseline is the current live
estimator); (2) range-Doppler processing over the 320 ms window to separate moving people from the
floor and ceiling; (3) use the complex CIR (phase) for interferometric bearing, and a third (rear)
microphone via multi-channel capture where the device allows it, for front/back and elevation;
(4) AAudio/MMAP capture and an early "near-range" output at ~16 ms for lower latency; (5) real
acoustic-inertial SLAM, with corridor-constrained heading correction (walls are parallel), acoustic
odometry from wall-range rates and loop closure, replacing the current dead-reckoned wall map;
(6) on-device phase-tracked self-clutter subtraction; (7) uncertainty calibration of the network on
held-out field sessions.

---

## Simulation results (Tests 1-3)

These come from `python tools/sim_acceptance.py --seeds 5`: classical estimator (no trained model),
calibrated direct-path template, alternating emitters, realistic Wi-Fi jitter and re-ordering,
footsteps and clothing noise, exact ground truth from the simulator.

| Metric (simulation, 5 seeds) | mean | min | max |
|---|---|---|---|
| Test 1 wall MAE, both walls (cm) | 1.5 | 1.0 | 2.0 |
| Test 1 wall error p90 (cm) | 3.4 | 2.2 | 6.1 |
| Test 1 wall coverage, worse side (%) | 98.0 | 98.0 | 98.0 |
| Test 1 phantom-obstacle rate in a clear corridor (%) | 0.1 | 0.0 | 0.3 |
| Test 2 closed door: error of the distance shown at the 40 cm stop (cm) | 0.4 | 0.3 | 0.5 |
| Test 2 closed door: first detection range (m) | 3.7 | 3.6 | 3.8 |
| Test 2 open doorway: frames "clear" from 0.4 m before to 1.0 m after the door plane (%) | 98.6 | 93.2 | 100.0 |
| Test 3 person: detection delay after fully entering the path (ms) | 728 | 640 | 840 |
| Test 3 person: recovery delay after the path clears (ms) | 16 | 0 | 40 |
| Test 3 person: frames "clear" 1.3-4.3 s after recovery (%) | 100 | 100 | 100 |

Test 3 with a flat board pushed toward a standing user: detected at 2.4 m about 0.3 s after it
appears and tracked to 1.9 m. It is then lost while it crosses the floor/ceiling band and
re-acquired at 1.0 m (see Failure modes).

| Test 1 corridor (seed 0) | Test 2 closed door | Test 3 person |
|---|---|---|
| ![](docs/img/sim_test1_corridor.png) | ![](docs/img/sim_test2_door.png) | ![](docs/img/sim_test3_obstacle.png) |

**Read these numbers as a software-correctness check, not as expected field accuracy.** I wrote the
simulator together with the estimators, so they share assumptions: an ideal image-source world,
known geometry, no furniture, no frequency-dependent materials, an idealised loudspeaker. Real
corridors will produce larger errors. The field Test 1 MAE is the number that counts.

## Field results (Galaxy S26, Nov 2026)

| Test | Metric | Result |
|---|---|---|
| 1 | MAE left / right / both vs tape (cm), coverage | **7.8 / 6.0 / 6.9 cm**, p90 14.5 cm, coverage 94 % / 100 % (10 walks); **12.3 / 6.0 / 9.0 cm** including the one failed walk (11 walks) |
| 2 | First detection range; distance shown at the 40 cm stop; doorway clear fraction | Closed door: first seen 0.9-2.7 m, alarm before the door 3/3, at the 40 cm stop shown only 5-44 % of the time and reading 48-54 cm (+8 to +14 cm). Open 80 cm doorway: 91 % of walking frames clear (85 % within ~1 m of the frame), brief false alarms 0.5-1.9 s per pass |
| 3 | Detection latency after the helper's MARK; recovery time | Wooden shelf 80 x 50 cm (best of 3 rounds): alarm 0.05-0.64 s after it appeared, at its true distance (0.46-0.99 m), but on for only 17-31 % of the time it stood there; CLEAR again within 0.02-0.37 s; the door behind it detected 3/3. First round: not detected in 2 of 3 runs |
| 4 | Latency table (column above) | echo -> screen **56 ms p50** (40 ms to fused state + 16 ms paint); chirp -> screen 90 ms p50; 25 Hz |
| Video | 3-minute recording | [Video.mp4](Video.mp4) (in this repository) |

### Test 1 details: hand-held walk in a narrow home corridor

**Setup.** Corridor 1.03 m wide at the start, 1.16 m over a 60 cm stretch where the right wall steps
out 13 cm (70-130 cm after the start line), 1.04 m at the end; 1.6 m measured length, closed door
beyond; ceiling 2.14 m. Three taped lanes: 40 cm from the left wall; 58 cm from the left wall
(centre of the wide part); 40 cm from the right wall (following the step). MARK (Volume-Up) at four
cross lines splits every walk into before / inside / after the wider stretch, each with its own tape
distances (`gt/corridor_*_lane.yaml`). Phone upright in landscape, held by the long edges; slow walk
(5-25 s per pass). Classical estimator (no trained model), direct-path template from a 20 s hand-held
recording, range offset +5.2 cm from the stationary check. Numbers below come from the final code
replayed over the recordings (`daredevil replay` + `evaluate corridor`); for the last 7 walks this is
identical to what the live screen showed, the first two left-lane walks were recorded while two
since-fixed bugs (stale acquisition code, far re-anchor) were active.

| Lane (walks) | MAE left | MAE right | MAE both | p90 | Coverage L / R |
|---|---|---|---|---|---|
| 40 cm from left wall (4) | 8.5 cm | 5.3 cm | 6.8 cm | 14.0 cm | 89 % / 100 % |
| centre, 58 cm from left (3 + 1 failed) | 6.6 cm (19.9 with the failed walk) | 5.4 cm | 6.0 cm (12.4) | 12.6 cm | 96 % / 100 % |
| 40 cm from right wall (3) | 7.9 cm | 7.4 cm | 7.6 cm | 15.8 cm | 97 % / 100 % |
| **All (10 / 11)** | **7.8 / 12.3 cm** | **6.0 / 6.0 cm** | **6.9 / 9.0 cm** | 14.5 / 15.5 cm | 94 % / 100 % |

Stationary checks in the same session series (pole and hand-held, 20 s each): 60 / 280 cm → 58.8 /
281.8 cm; 100 / 160 cm → 100.7 / 160.8 and 101.4 / 160.6 cm; 40 / 216 cm → 45.2 / 216.6 cm.

**Why the walk is ~5x worse than simulation (1.5 cm) - observed, not assumed:**
* *Own-body echo.* Held ~50 cm in front of the chest, the torso returns a broadside echo at ~0.5 m,
  the same range as the walls of a 1 m corridor. In one centre-lane walk it hid the 58 cm left wall
  for 14 s and a far echo (1.9 m) was shown instead (MAE 60 cm). Holding the phone ~20 cm from the
  chest moves that echo into the ignored < 30 cm zone; the one centre walk with that grip was the
  best (4.9 cm both walls) - one walk, so not yet a general result.
* *Hand echoes.* Fingers and palm echo 10-25 cm from the phone ends; side walls closer than 30 cm
  are therefore not reported, and the 40 cm lanes sit at the edge of that zone (left-lane left wall
  reads ~6-8 cm short on average).
* *Steps in the wall.* The 13 cm step is followed with ~0.5 s lag; with stretches of only 30-60 cm,
  the lag is a visible part of the right-lane error.
* *Short walks and manual MARK timing* (a press 0.1 s late at 0.3 m/s is 3 cm of position).

### Test 2 details: closed door vs open doorway (hand-held, Nov 30)

**Setup.** Room with the door straight ahead; start 2.90 m from the door (no longer run-up available);
at the 40 cm stop line the nearest objects are 0.60 m left and 0.93 m right; ceiling 2.55 m. Phone in
the "close grip" (upright, ~20 cm in front of the chest, floor-to-phone 1.10 m), direct-path
calibration recorded in that grip, normal walking steps (the step detector registers them), one
MARK (Volume-Up) at the stop / while passing the frame. Classical estimator, no trained model.

| Closed door, walk | First frontal detection | At the 40 cm line: frames with a distance shown | Distance shown (median) | Alarm before reaching the door |
|---|---|---|---|---|
| 1 | 2.67 m | 44 % | 0.52 m (+12 cm) | yes |
| 2 | 0.9 m | 5 % | 0.54 m (+14 cm) | yes |
| 3 | 1.7 m | 41 % | 0.48 m (+8 cm) | yes |

| Open doorway (80 cm wide), walk | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| walking frames "clear" (no obstacle < 1.5 m) | 93 % | 95 % | 80 % | 97 % | 90 % | 93 % |
| clear from ~1 s before to ~1.5 s after the frame | 79 % | 87 % | 87 % | 85 % | 87 % | 83 % |
| false-alarm time (longest flash) | 0.64 s (0.36) | 0.48 s (0.20) | 1.88 s (0.64) | 0.60 s (0.08) | 1.36 s (0.24) | 0.84 s (0.20) |

**Reading.** The system does tell the two cases apart - the closed door raises the alarm on every
approach, the open doorway is mostly clear - but neither is clean: the closed door flickers at the
stop and reads 8-14 cm long, and the 80 cm frame produces short false alarms (0.3-0.5 m "obstacles",
i.e. the jambs 40 cm to each side) just before the user passes through. Simulation: 0.4 cm error at
the stop and 98.6 % clear through the doorway.

**Why (from the recordings).** (1) With the screen toward the user both loudspeakers radiate toward
the user and sideways, not toward the door, so the door echo is weak while the user's own body and
hands return strong echoes at 0.2-0.5 m; a linear two-microphone array cannot tell "ahead" from
"behind". (2) Hand-held, the side-wall classifier also picks up door/body echoes, and the rules that
prevent phantom obstacles (echoes at side-wall range are not frontal; a near track must be re-measured
every two frames) then also hide the door. Two relaxations of those rules were tried on these
recordings and reverted: each recovered some door frames but brought back false alarms on approach
and lowered the simulated doorway result (98.6 -> 95.0 %). (3) The jambs of an 80 cm frame pass 40 cm
from the phone, inside the range where bearing-from-motion is not yet observable.

**Earlier attempts, kept for the record.** In a 1.03 m wide corridor (Nov 29) the door at 40 cm and
both walls at 0.45-0.50 m merged into one echo cluster and the door was not reported at the stop
(geometry unsuitable for this test). A first room round without the close-grip calibration (Nov 30)
gave a false "obstacle 0.21 m" from the user's own body, fixed by ignoring frontal echoes closer than
`front_min_range_m` = 0.30 m.

**What would improve it** (not done): train the network on COLLECT walks with camera labels of this
phone and grip (the self-supervised path in `training/`), so the body / frame / door echo patterns
are learned rather than hand-ruled; a grip with the screen facing forward (speakers toward the
obstacle), which needs the left/right channel mapping to follow.

### Test 3 details: sudden obstacle in the dark (hand-held, Nov 30)

**Setup.** Same room, lights off, user walking slowly from the 2.90 m start toward the closed door
(close grip, screen toward the user). A helper standing off to the side steps an obstacle into the
path about 1.40 m from the starting point, holds it ~3-7 s, and removes it; the user presses MARK on
"in" and on "out". The obstacle in every run was a **wooden shelf, 80 x 50 cm**, held upright. The user
was already walking when it appeared, so it was typically 0.4-0.6 m ahead at "in" (1.40 m minus the
0.85-1 m walked, from the step counter). The closed door at the end is a second, static obstacle.

| Round (3 runs each) | Alarm after the obstacle appeared | First distance shown | Alarm on while it stood there | CLEAR after "out" | Door at the end |
|---|---|---|---|---|---|
| Round 1 | not detected in 2 runs; the 3rd showed only the user's own echo (0.30-0.37 m, present before "in") | - | 0-30 % | 0.03 s | 3/3 detected |
| Round 2 | 1.45-2.49 s | 0.47-0.97 m | 4-42 % | 0.00-0.03 s | 3/3 detected |
| Round 3 | **0.05-0.64 s** | 0.46-0.99 m (its true distance) | 17-31 % | **0.02-0.37 s** | 3/3 detected |

Simulation (person-sized reflector): 0.73 s detection, 16 ms recovery. In round 3 the helper waited
beside the path with the shelf, and 0.16-1.40 s of alarm occurred before "in" - partly that real echo
(the shelf being moved into place), partly the user's own; the recordings cannot separate the two.

**Reading.** In the best round the sequence works - the shelf is caught within about half a second at
its true distance, the alarm clears as soon as it is removed, and the door behind it is then reported -
but the alarm is on only a quarter of the time the shelf stands there, and the same shelf was missed
entirely in round 1 (the raw echo between 0.7 and 2.6 m rose by at most 1.5-3 dB). A flat reflector
returns sound to the phone only when it faces it squarely; a few degrees of tilt send the echo past
the phone, which is the most likely cause of the round-to-round variation (the shelf's angle was not
controlled). Same physics as Test 2: weak forward radiation with the screen toward the user and strong
own-body echoes. A person (fabric absorbs 18-21 kHz) was not tested and is expected to be harder.

**Tried and rejected.** Lowering the detection thresholds (`min_peak_db` 12 -> 9, CFAR 6 -> 5 dB),
replayed over all Test 1-3 recordings, caught the board after 0.03-0.73 s but multiplied false alarms:
28-103 alarm frames before the board appeared (was 10-12), doorway "clear" 91 -> 77 %, corridor
false-alarm time 2-6 % -> 15-20 %. Kept the original thresholds. Added instead an option to hold the
phone with the screen toward the path (`geometry.screen_faces_user: false`, left/right from gravity
follows) so the earpiece speaker radiates forward - **not yet measured**.

## Testing

```bash
python -m pytest -q          # 44 tests, ~45 s on a 2-core VM
```
* **DSP:** chirp band, sidelobes and cross-polarity; ring buffer with gaps and re-ordering;
  direct-path lock to the exact emission samples; packet loss; template vs CLEAN suppression;
  self-clutter discovery; pseudo-stereo detection.
* **Fusion:** EKF convergence with outlier gating; tracker confirmation in 80 ms and drop after
  release; Doppler sign; static-while-walking clutter learning; clock offset + drift under
  asymmetric jitter (< 1 ms error).
* **Neural runtime:** logits decoding; a hand-built ONNX model drives the full pipeline in neural
  mode; the exact DaredevilNet graph runs in ONNX Runtime; feature-hash mismatch is rejected.
* **Live transport:** a real UDP server, a virtual phone with clock sync, a WebSocket client with
  render acks, HTTP static serving and path-traversal rejection.
* **Acceptance in simulation:** Tests 1-3 thresholds and the latency report.
* **Auto-labelling geometry:** wall distances from synthetic depth maps with tilt and yaw, 12%
  depth-scale error correction, closed door vs open doorway, image-rotation and intrinsics
  bookkeeping.
* **Kotlin parity:** compiles `Chirp.kt`/`Protocol.kt` with a Kotlin compiler; samples equal scipy to
  1e-9; int16 loop buffers bit-identical; every packet type parses in Python. This caught a real
  camera-header size bug (48 vs 50 bytes).
* `scripts/check_android_kotlin.sh` type-checks the whole Android app against API stubs without the
  SDK; the Kotlin JUnit tests are in `android/app/src/test`.

## Limitations and what was not verified

* **Field accuracy comes from one phone, one person, one home** (Galaxy S26, Nov 27-30, 2026): Test 1
  in a 1.03-1.16 m corridor, Tests 2-3 in one room. Other phones, grips and buildings will differ;
  every recording is in `sessions/` and can be re-evaluated with `daredevil replay` + `evaluate`.
* **The network is not trained.** All field numbers come from the classical estimator. The training
  loop, ONNX export and Depth Anything labelling were not executed (no COLLECT walks were recorded);
  their inputs and outputs are tested (dataset builder, geometry, ONNX runtime contract).
* **Obstacles ahead are the weak point** (Tests 2-3): late and intermittent detection hand-held. The
  screen-forward grip (`screen_faces_user: false`) that should help was implemented but not measured.
* **Ground truth is tape-measured and MARK-timed by hand:** a few cm of position error per segment
  boundary; Test 3 obstacle distance at "in" is inferred from the step counter.
* **The Docker image was not built** (no registry access during development); the Dockerfile uses only
  `python:3.11-slim` + pip. The native Windows setup is the one used for all field results.
* **The wall map is dead-reckoned** (IMU step-based odometry, no loop closure): a visual aid, not
  metric SLAM.
* Verified on the device since the first draft: the Android app builds and runs (Android Studio,
  SM-S942B); `UNPROCESSED` capture is not offered and `CAMCORDER` gives true stereo; phone-side
  buffering and Wi-Fi latency are measured (table above).

## Troubleshooting

| Symptom | Fix |
|---|---|
| Visualiser shows no data | PC and phone on the same network (not a guest network); firewall script run; the IP in the app is the one printed by `serve`; Windows network profile set to *Private* |
| `lock` low / "Weak direct path" | Media volume max, Dolby Atmos/Adapt Sound off, nothing covering the speakers or mic holes |
| `landscape NO` | Hold the phone in landscape with the screen toward you |
| `pseudo_stereo_suspected: true` | Try `CAMCORDER`, then `VOICE_RECOGNITION` as the source |
| `tx both` while TX = ALTERNATE | The device mixes channels to both speakers; set `geometry.emitters` explicitly or use the classical estimator with care; please report the HELLO payload |
| `clock no sync` | UDP replies blocked (firewall, Docker proxy): run natively and check the firewall rule |
| Phantom obstacle at ~0.4 m | Recalibrate the direct path in your exact walking grip |
| Model refused: "feature hash" | The model was trained with a different config; retrain or use its config |
