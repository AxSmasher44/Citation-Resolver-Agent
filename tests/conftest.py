import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIX = Path(__file__).resolve().parent / "fixtures"

from resolver import config as config_mod  # noqa: E402
from resolver.runlog import RunLog  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(config_mod.load())
    c["_base_dir"] = str(tmp_path)
    return c


@pytest.fixture
def cfg_model(cfg):
    """Config with the model filled in with dummy values, for tests only."""
    cfg["model"]["name"] = "test-model"
    cfg["model"]["limits"].update(rpm=10, rpd=100, tpm=100000, tpd=1000000)
    return cfg


@pytest.fixture
def log(tmp_path):
    return RunLog(tmp_path / "runs", "test-run")


def events(log):
    return [json.loads(l) for l in log.path.read_text().splitlines()]


class FakeClock:
    def __init__(self, t=1000.0, wall=1_800_000_000.0):
        self.t, self.w = t, wall

    def clock(self):
        return self.t

    def wall(self):
        return self.w

    def sleep(self, s):
        self.t += s
        self.w += s


@pytest.fixture
def clock():
    return FakeClock()


def load_fixture(name):
    p = FIX / name
    return p.read_text() if p.suffix == ".xml" else json.loads(p.read_text())
