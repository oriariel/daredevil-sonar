"""Generate simulated pre-training sessions (randomised corridors, doors, people, materials).

    python -m training.make_sim_data --n 300 --out sessions/sim_train --workers 4

Pre-training on simulation teaches the network the image-source structure
(two-microphone delays, emitter alternation, Doppler, body clutter); the
real pseudo-labelled walks then fine-tune it to the actual S26 acoustics.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from daredevil.cli import _calibrate_dp, simulate_session  # noqa: E402
from daredevil.config import Config  # noqa: E402

NAMED = ["corridor_walk", "door_approach", "doorway_pass", "dynamic_obstacle", "board_approach"]


def _one(args):
    i, out, cfg_path = args
    cfg = Config.load(cfg_path)
    name = NAMED[i] if i < len(NAMED) else "random"
    d = out / f"{i:04d}_{name}"
    if (d / "packets.bin").exists():
        return d
    simulate_session(cfg, name, d, seed=1000 + i, tx="alternate", process=False)  # features built later
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="sessions/sim_train")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = a.config if Path(a.config).exists() else None
    cfg = Config.load(cfg_path)
    cal = out / "calibration"
    if not (out / "device_sim.npz").exists():
        simulate_session(cfg, "calibration", cal, seed=11, tx="alternate", process=False)
        _calibrate_dp(cfg, cal, out / "device_sim.npz")
    with ProcessPoolExecutor(a.workers) as ex:
        for d in ex.map(_one, [(i, out, cfg_path) for i in range(a.n)]):
            print("rendered", d)
    print(f"next: python -m training.build_dataset {out}/0* --out data/sim --calibration {out}/device_sim.npz")


if __name__ == "__main__":
    main()
