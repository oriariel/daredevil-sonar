# Offline self-supervised training

The camera is used **only here**, offline, on your own data-collection walks (assignment §3).
At evaluation time the network sees nothing but ultrasonic echoes and IMU.

```
COLLECT walks (camera ON)          simulation (randomised rooms)
        │ packets.bin + frames/            │ packets.bin + gt.csv
        ▼                                  │
 training/autolabel.py                     │
 Depth Anything V2 (metric, indoor)        │
 + gravity levelling + floor-scale fix     │
        │ labels.csv                       │
        ▼                                  ▼
 training/build_dataset.py  ── replays every session through the LIVE pipeline
        │ data/<source>/<session>.npz   (same DSP, same calibration, feature hash)
        ▼
 training/train.py  ── pre-train on sim, fine-tune on real, validate on held-out sessions
        │ model.onnx + model.json
        ▼
 python -m daredevil serve --model models/s26/model.onnx
```

## 1. Collect (about 30-45 minutes of walking)

On the phone choose **COLLECT (camera ON)**, remove the tape for these walks only, keep the same
grip as in the tests (landscape, top edge left, rear camera forward). The app streams audio + IMU
(UDP) and 8 fps JPEG frames (TCP 9101) to the server, which stores them in the same session folder.

Cover the variety the tests need, in several corridors and rooms:
* corridor walks with lane changes (both walls, different widths, doors along the walls);
* approaches to closed doors / walls, stopping at 0.3-1.0 m; passes through open doorways;
* a helper stepping in and out, a board moved toward you; standing still; slow and normal speed;
* different floors (carpet / tile), curtains or soft walls if available (these teach "weak echo").

Lighting must be good during COLLECT (the depth network needs it); the trained system then works in
the dark because it only uses sound.

## 2. Pseudo-label

```bash
pip install -r requirements-train.txt
python -m training.autolabel sessions/<collect sessions...> --phone-height 1.25 --camera-offset 0.05 --overlays
```
`--camera-offset`: distance from the phone's centre to the main rear camera along the long axis,
positive toward the top edge (measure it on your S26). Check `label_overlays/*.jpg` and
`labels_stats.json` (`floor_ok` should be > 0.7; `scale_median` near 1.0 +- 0.15).

Default model: `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` (use `-Base-`/`-Large-` on a
GPU for better labels). Verify the model card and its licence before use.

## 3. Build datasets

```bash
python -m training.make_sim_data --n 300 --out sessions/sim_train --workers 4      # rendering: minutes
python -m training.build_dataset sessions/sim_train/0* --out data/sim --calibration sessions/sim_train/device_sim.npz
python -m training.build_dataset sessions/<collect sessions> --out data/real --calibration calibration/device.npz
```
Use the **same** `calibration/device.npz` and config as the live server; a different chirp, range grid
or history changes the feature hash, and the server will refuse the model.

## 4. Train and export

```bash
python -m training.train --data data/sim --out models/pretrain --epochs 30
python -m training.train --data data/real --init models/pretrain/model.pt --out models/s26 --epochs 25 --lr 5e-4
```
Validation is by **held-out sessions** (never random frames, which leak through temporal correlation).
The script prints MAE / recall / false-positive rate per target each epoch, exports `model.onnx`,
checks ONNX-vs-PyTorch parity, and writes `model.json` (feature hash, metrics, session split).

## 5. Evaluate

```bash
python -m daredevil replay sessions/<LIVE test session> --model models/s26/model.onnx --out estimates_nn.csv
python -m daredevil evaluate corridor sessions/<session> --gt gt_corridor.yaml --estimates estimates_nn.csv
```
`neural.mode: hybrid` in the config combines the network with the classical peak estimator.

## Status in this repository

The label geometry (`geometry_from_depth.py`), dataset building and augmentation are unit-tested
(`tests/test_autolabel_geometry.py`, `tests/test_training_data.py`). The PyTorch training loop and the
Depth Anything inference could **not** be executed in the development environment (no PyTorch
available offline); run `python -m training.train --epochs 1 ...` once as a smoke test before a long run.
