# Requirements, inferred requirements and traceability

The assignment PDF contains section headings **4A Mobile Acoustic & IMU Transceiver (Client)**,
**4B Local Compute Server (Signal Processing, AI & Fusion Engine)** and **4C Live 3D Sonar &
Geometry Visualizer** with no body text. The requirements below are **inferred** from the stated
objective (§2), rules (§3) and acceptance tests (§5). Each one is marked *[stated]* (the PDF says
it explicitly) or *[inferred]* (derived by me), and traced to where it is implemented and verified.

**Title vs body.** The PDF's file title reads "Real-Time Neural VIO & SLAM", while its body specifies
an acoustic-inertial sonar with zero runtime vision. I built to the body. The "VIO/SLAM" aspects are
covered by IMU-driven state estimation (EKF, tracker) and a dead-reckoned wall map. Full acoustic
SLAM with loop closure is listed under future improvements in the README.

Status legend: **Implemented + tested here** (automated test in `tests/`), **Implemented, field
verification pending** (needs the real phone / corridor), **Not verifiable here** (no Android SDK /
PyTorch in the development sandbox; see README → Limitations).

## Stated global requirements

| ID | Requirement | Source | Implementation | Status |
|---|---|---|---|---|
| G1 | Emit near-ultrasonic chirps 18-21.5 kHz from the phone speaker | §2 [stated] | `core/Chirp.kt`, `daredevil/chirp.py` (LFM 18.0->21.5 kHz up / 21.5->18.0 kHz down) | Implemented + tested (`test_chirp_protocol`, Kotlin/scipy sample parity `test_kotlin_parity`) |
| G2 | Stream raw **stereo** microphone audio at **48 kHz** | §2 [stated] | `AudioIO.kt` (AudioRecord 48 kHz, CHANNEL_IN_STEREO, PCM16, source UNPROCESSED with fallback) | Implemented; parity-tested encoding; on-device check pending |
| G3 | Stream **6-axis IMU** telemetry | §2 [stated] | `ImuStreamer.kt` (accelerometer + gyroscope, 200 Hz, BOOTTIME timestamps) | Implemented; on-device check pending |
| G4 | Over the **local Wi-Fi** network to a **local compute server** | §2 [stated] | UDP 9100 (`UdpLink.kt` <-> `daredevil/server.py`), clock sync, loss accounting, jitter buffer | Implemented + tested (`test_live_server`, real sockets) |
| G5 | **All** signal processing, AI inference and state estimation on the server | §2 [stated] | The phone only plays a fixed buffer, captures, timestamps and sends | Implemented (by design) |
| G6 | Real-time processing of CIRs fused with inertial motion | §2 [stated] | `dsp.py` (matched filter -> CIR), `imu.py`, `fusion.py` (IMU-driven EKF + tracker), 25 Hz | Implemented + tested |
| G7 | Estimate wall proximity, corridor width, approaching obstacles | §2 [stated] | Lateral EKF (`d_left`, `d_right`, `width`), front tracker (`d_front`, TTC, alert) | Implemented + tested (simulation) |
| G8 | Operate completely blind, camera covered during evaluation | §2/§3 [stated] | LIVE mode never instantiates the camera; CAMERA permission only requested in COLLECT mode; server shows `camera OFF` from the HELLO flags | Implemented |
| G9 | Camera only offline, to generate self-supervised pseudo-depth labels | §3 [stated] | COLLECT mode (`CameraCollector.kt`) + `training/autolabel.py` (Depth Anything V2 metric) + `geometry_from_depth.py` | Implemented; label geometry tested on synthetic depth; network inference not run here |
| G10 | Allowed tools: open-source transport / visualisation | §3 [stated] | UDP + WebSocket (stdlib), Three.js | Compliant |
| G11 | Git repository with Docker setup or clean Conda/venv instructions | §5 [stated] | `Dockerfile`, `docker-compose.yml`, `environment.yml`, `requirements*.txt`, README | Implemented (Docker build not executed here: no registry access) |
| G12 | Offline auto-labelling and training scripts in the repo | §5 [stated] | `training/autolabel.py`, `build_dataset.py`, `make_sim_data.py`, `train.py`, `model.py` | Implemented; numpy parts tested; PyTorch run not possible here |
| G13 | 3-minute video, tape visibly over all cameras in Tests 1-3 | §5 [stated] | Shot list in `docs/TEST_PROCEDURES.md`; visualiser layout designed for screen capture | **Your deliverable** (requires the physical phone) |
| T1 | Test 1: real-time left/right wall distance tracking + MAE vs tape measure | §5 [stated] | Fused `d_left/d_right`, MARK events, `daredevil evaluate corridor` with a YAML ground truth | Implemented + tested in simulation; field MAE pending |
| T2 | Test 2: reflection-peak detection + frontal countdown at a closed door, unobstructed clearance through an open doorway | §5 [stated] | A-scan with CFAR peaks + fused markers, front tracker, `evaluate door/doorway` | Implemented + tested in simulation; field run pending |
| T3 | Test 3: sudden obstacle detection in darkness + smooth recovery | §5 [stated] | Front tracker (2-of-3 confirmation, coasting, deletion), alert, `evaluate obstacle` | Implemented + tested in simulation (see README for its limitation) |
| T4 | Test 4: README performance report (latency breakdown, calibration assumptions, retrospective) | §5 [stated] | README §Test 4 | Implemented (measured server numbers; phone/Wi-Fi numbers come from `evaluate latency` on your session) |

## 4A - Mobile Acoustic & IMU Transceiver (inferred)

| ID | Inferred requirement | Rationale | Implementation |
|---|---|---|---|
| A1 | Disable all OS audio processing (AGC, noise suppression, echo cancellation) | They remove or distort exactly the self-generated echoes | `MediaRecorder.AudioSource.UNPROCESSED` when `PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED` is true, else VOICE_RECOGNITION; choice in the UI; actual source reported in HELLO |
| A2 | Deterministic chirp timing, no underruns | Jittery emission would smear the CIR | AudioTrack **MODE_STATIC** two-period loop (no app thread), shared codec clock with capture |
| A3 | Per-packet capture timestamps on a clock shared with the IMU | Latency audit + audio/IMU/camera alignment | `AudioRecord.getTimestamp(TIMEBASE_BOOTTIME)`; IMU and camera converted to BOOTTIME |
| A4 | Small packets below the Wi-Fi MTU, low buffering | Avoid IP fragmentation, keep latency low | 240 frames (5 ms) = 1004-byte datagrams |
| A5 | Clock synchronisation with the server | Network latency measurement needs a common time base | SYNC_REQ/RESP/REPORT every 250 ms; server fits offset + drift on min-RTT samples |
| A6 | Ground-truth event marking while walking blind | Test 1 MAE needs time-aligned tape-measure segments | MARK button and **Volume-Up** key -> EVENT packets |
| A7 | Keep Wi-Fi in low-latency mode, screen on | Wi-Fi power save adds tens of ms of jitter | `WIFI_MODE_FULL_LOW_LATENCY` lock, `FLAG_KEEP_SCREEN_ON` |
| A8 | Hard separation between LIVE (no camera) and COLLECT (camera) | §3 zero-runtime-vision rule must be demonstrable | Two modes, camera code only in COLLECT, on-screen banner, HELLO flag shown in the visualiser |
| A9 | Device-independent transmit routing | Unknown channel->speaker mapping on the S26 (and rotation-dependent) | Alternating single-speaker transmission; the server detects the emitting end from direct-path timing |

## 4B - Local Compute Server (inferred)

| ID | Inferred requirement | Implementation | Verification |
|---|---|---|---|
| B1 | Robust ingest: loss, re-ordering, jitter | Frame-indexed ring buffer, 30 ms jitter buffer, invalid-frame flagging | `test_dsp_calibration` (gaps, re-ordering, packet loss), `test_live_server` |
| B2 | Self-synchronising frame extraction | Direct-path lock (pair of alternating sweeps), PLL tracking, re-acquisition, latency guard | `test_sync_locks_on_direct_path`, `test_sync_survives_packet_loss` |
| B3 | Pulse compression and direct-path / self-clutter removal | Analytic matched filter (Hann RX weighting), calibrated short-support template, CLEAN fallback | `test_calibration_template_beats_clean` |
| B4 | Learned estimator with calibrated uncertainty | DaredevilNet (range-axis U-Net + IMU FiLM + distributional heads) via ONNX Runtime; feature-hash check | `test_neural_runtime` (contract, end-to-end pipeline in neural mode, hash mismatch rejection) |
| B5 | Physics baseline usable before any training | CFAR + two-microphone image-source classifier | `test_end_to_end` |
| B6 | Acoustic-inertial fusion | IMU orientation/steps/speed, lateral EKF, front multi-target tracker, clutter map, Doppler correction | `test_imu_fusion_clock`, `test_end_to_end` |
| B7 | Per-frame latency audit | Every state carries capture/network/queue/DSP/NN/filter/viz times; `evaluate latency` | `test_live_server`, `test_latency_report` |
| B8 | Recording + exact offline replay | `packets.bin` raw log, `daredevil replay` with any config/model | `test_training_data`, all simulation tests use replay |
| B9 | No train/serve skew | Dataset built by replaying sessions through the live pipeline; feature hash stored in the model | `test_feature_hash_mismatch_rejected` |

## 4C - Live 3D Sonar & Geometry Visualizer (inferred)

| ID | Inferred requirement | Implementation |
|---|---|---|
| C1 | 3D view of the phone, both walls, the frontal obstacle and echo detections, live | Three.js scene in `daredevil/web/app.js` (walls with uncertainty-scaled opacity, obstacle panel turning red on alert, phone attitude from gravity, echo spheres) |
| C2 | Numeric distances in metres/cm with uncertainty, corridor width, TTC, alert | Readout tiles + alert banner (icon + text, not colour alone) |
| C3 | Raw evidence for Test 2 "reflection peak detection" | A-scan: both microphones' echo profiles, CFAR peak markers, fused distance markers, learned clutter bands |
| C4 | Temporal view for Tests 1 and 3 | B-scan range-time waterfall (echo and motion modes) with fused tracks overlaid |
| C5 | Geometry / wall mapping | Dead-reckoned top-view wall map (trail + left/right/front wall points) |
| C6 | Latency visible live (Test 4) | Stacked latency bar + p50/p95 table, browser render acknowledgements |
| C7 | Compliance visible on video | Pills: camera OFF/ON, landscape check, lock quality, DP suppression, clock sync, packet loss, test label |
| C8 | Works without internet | 2D panels need nothing external; 3D loads Three.js from `web/vendor` (`tools/vendor_three.py`) or a CDN |
