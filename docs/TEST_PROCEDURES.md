# Field test procedures and the 3-minute video

Everything below is done with **black electrical tape over every camera lens** (rear cluster *and*
the front selfie camera) and the app in **LIVE** mode (green banner "CAMERA DISABLED"). Keep the
tape visible in the video for Tests 1-3.

## 0. One-time setup (about 10 minutes)

1. **Measure** with a ruler and enter them in `calibration/device.yaml` (create it):
   ```yaml
   geometry:
     mic_baseline_m: 0.146      # top-edge mic hole to bottom-edge mic hole of YOUR S26
     phone_height_m: 1.25       # floor to phone centre in your walking posture
     ceiling_height_m: 2.60     # corridor ceiling height
     temperature_c: 22          # room temperature (sets the speed of sound)
   ```
2. **Phone settings:** media volume to maximum (button in the app), Dolby Atmos / Adapt Sound /
   equaliser **off**, Battery saver off, same Wi-Fi as the PC (a 5 GHz network or the PC's hotspot;
   avoid guest networks with client isolation).
3. **Channels:** start LIVE, rub a finger over the **top-edge** microphone hole for 3 s, STOP, then
   `python -m daredevil calibrate channels sessions/<that session>`.
4. **Direct-path calibration:** stand in an open area (nothing within 1.5 m except yourself), hold
   the phone exactly as during the tests (below), START, stand still 6 s, STOP, then
   `python -m daredevil calibrate direct-path sessions/<that session>` -> `calibration/device.npz`.
   The report must show `pseudo_stereo_suspected: false` and lists the self-clutter (your torso) range.
5. **Range offset (one-off, ~2 min):** fix the phone where it has at least 0.8 m to each side wall,
   tape-measure phone centre to left and right wall, START, stay away from the phone for 20 s,
   STOP, then
   `python -m daredevil calibrate range-offset sessions/<that session> --left 1.00 --right 1.60`
   (your distances in metres). It stores `geometry.range_offset_m` (the S26 measured +5.2 cm).
   A warning means the echoes disagree; re-check the tape and repeat.
6. **Step length (optional, improves speed/TTC):** walk exactly 10 m normally, then
   `python -m daredevil calibrate step-length sessions/<session> --distance 10`.

**Grip (all tests):** landscape, screen toward you, **top edge to your left**, rear camera (taped)
pointing forward, arm half-extended (~40 cm in front of the chest), phone vertical, at chest height.
The visualiser's `landscape` pill must be green.

## Test 1 - blindfolded corridor walk (wall proximity and corridor width)

**Prepare (tape measure):** corridor width `W` at 3 places (use the mean). Mark three lanes with
floor tape parallel to the walls: near-left (phone centre 0.45 m from the left wall), centre (W/2),
near-right (0.45 m from the right wall). Along the corridor mark six crossing lines so that each
lane has a straight segment of at least 2 m:

```
start |--centre--| shift |--LEFT lane--| shift |--centre--| shift |--RIGHT lane--| end
              MARK1      MARK2       MARK3     MARK4    MARK5     MARK6         MARK7
```

**Run:** app test label "Test 1", START. Walk at a normal pace, keeping the phone centre over the
lane tape. Press **Volume-Up (MARK)** each time your front foot crosses a crossing line.

**Ground truth file** `gt_corridor.yaml` (distances from the PHONE CENTRE):
```yaml
corridor_width_m: 1.80
trim_s: 0.4
segments:
  - {from_mark: 2, to_mark: 3, d_left: 0.45}
  - {from_mark: 4, to_mark: 5, d_left: 0.90}     # = W/2
  - {from_mark: 6, to_mark: 7, d_left: 1.35}     # = W - 0.45
```
**Evaluate:** `python -m daredevil evaluate corridor sessions/<session> --gt gt_corridor.yaml`
prints the per-segment and overall **MAE (cm)** and writes `eval_corridor.png`. Paste the table into
the README "Field results" section.

## Test 2 - closed door vs open doorway

Mark a floor line exactly **0.40 m** in front of the closed door (tape measure from the door surface).
**Closed door:** label "Test 2", START ~4 m away, walk steadily, stop with the **phone's front face**
over the 0.40 m line, press **Volume-Up (MARK) once**, stand still 3 s, STOP. (The MARK tells the
evaluation where the stop begins; a slow walk is often not registered as steps by the IMU.)
`python -m daredevil evaluate door sessions/<session> --stop 0.40` reports the first detection range,
the distance shown while standing and its error. On camera show the A-scan peak moving toward 0 m,
the FRONT tile counting down, and the alert.
**Open doorway:** same start, walk through the open doorway into the next room without stopping.
`python -m daredevil evaluate doorway sessions/<session>` reports the fraction of walking frames with
no obstacle under 1.5 m and the closest reported reflector.

## Test 3 - dynamic obstacle in pitch darkness

Turn off all lights (the phone screen may be dimmed; the system does not use light). Label "Test 3",
START, walk slowly. A helper steps into your path about 1.5 m ahead, **or** pushes a flat board
(~60 x 90 cm) toward the phone. Press MARK when the helper steps in and again when they step out
(the helper can say "in"/"out"). Stop if you get close.
`python -m daredevil evaluate obstacle sessions/<session>` reports the detection latency after the
first MARK, the detected range and the recovery time after the second MARK. A flat board is a much
stronger reflector than a person (see README "Failure modes").

## Test 4 - latency report

After any live run: `python -m daredevil evaluate latency sessions/<session>` and paste the table into
the README (Test 4, "Field measurement" column). Keep the browser on the server PC so `viz_ms` is valid.

## The 3-minute video (shot list)

| Time | Shot |
|---|---|
| 0:00-0:15 | Close-up of the phone: tape over every lens (rear cluster and selfie camera), app showing "LIVE SONAR - CAMERA DISABLED". Visualiser on the PC with the `camera OFF` pill. |
| 0:15-1:05 | **Test 1.** Split screen or picture-in-picture: walker in the corridor + visualiser. Show the LEFT/RIGHT tiles and the B-scan tracking the lane changes. End with the `evaluate corridor` MAE table on screen. |
| 1:05-1:45 | **Test 2.** Closed door: A-scan peak + FRONT countdown to ~0.40 m, alert banner; then the open doorway pass with FRONT "CLEAR". Show the tape line at 0.40 m. |
| 1:45-2:30 | **Test 3.** Lights off (film the screen; a phone torch on the *helper* only if needed for the camera, never on the sonar phone). Helper or board steps in: alert, distance, then recovery to CLEAR. |
| 2:30-3:00 | **Test 4.** Visualiser latency panel and the `evaluate latency` table; one sentence on the end-to-end number. |

Screen-record the PC with OBS (or Win+G Game Bar) at 1080p; film the walker with a second phone.
Press `1`, `2`, `3` in the visualiser to show the test badge if you did not set it in the app.
