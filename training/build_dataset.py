"""Build training arrays from recorded or simulated sessions.

    python -m training.build_dataset sessions/real/* --out data/real --calibration calibration/device.npz
    python -m training.build_dataset sessions/sim_train/* --out data/sim --calibration sessions/sim_train/device_sim.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from daredevil.config import Config  # noqa: E402
from daredevil.dsp import DirectPathTemplate  # noqa: E402
from training.data import build  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--calibration", help="direct-path template used for these sessions (same as live!)")
    a = ap.parse_args()
    cfg = Config.load(a.config if Path(a.config).exists() else None)
    tpl = DirectPathTemplate.load(a.calibration) if a.calibration else None
    for s in a.sessions:
        if Path(s).is_dir() and (Path(s) / "packets.bin").exists():
            build(Path(s), Path(a.out), cfg, tpl)


if __name__ == "__main__":
    main()
