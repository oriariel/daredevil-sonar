import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from daredevil.config import Config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return Config()


@pytest.fixture(scope="session")
def sim_device(cfg):
    from daredevil.sim.acoustics import DeviceModel
    return DeviceModel.from_config(cfg, emitters="alternate")


@pytest.fixture(scope="session")
def template(cfg, sim_device):
    """Direct-path calibration captured from a simulated 'open area' recording."""
    from daredevil.calibration import calibrate_from_audio
    from daredevil.sim.scenarios import make_scenario, render_session
    cal = render_session(make_scenario("calibration", cfg, 0), cfg, seed=11, device=sim_device)
    tpl, report = calibrate_from_audio(cal.audio, cfg)
    tpl.report = report
    return tpl


@pytest.fixture(scope="session")
def sim_sessions(tmp_path_factory, cfg, template):
    """Rendered + processed sessions for the acceptance-test scenarios (shared, ~25 s)."""
    from daredevil.cli import simulate_session
    root = tmp_path_factory.mktemp("sim")
    out = {}
    for name in ("corridor_walk", "door_approach", "doorway_pass", "dynamic_obstacle"):
        out[name] = simulate_session(cfg, name, root / name, seed=0, tx="alternate", template=template)
    return out


def rng():
    return np.random.default_rng(0)
