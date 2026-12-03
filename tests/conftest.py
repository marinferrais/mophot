"""Shared fixtures: a synthetic night (scene generator + minimal config)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "synthetic"))
from scene import make_night, write_positions_file  # noqa: E402


@pytest.fixture(autouse=True)
def _no_tap_network(monkeypatch):
    """Tests never reach the Gaia archives: a TAP job fails like an
    unreachable service unless a test installs its own fake (test_tap).
    Nor do they see the developer's archive credentials (environment,
    ~/.netrc): a test that wants some sets them itself."""
    import os

    from mophot import tap

    def offline(url, adql, timeout, session=None):
        raise ConnectionError("TAP network disabled in tests")

    monkeypatch.setattr(tap, "_run_job", offline)
    monkeypatch.setenv("NETRC", os.devnull)
    for names in tap.ENV.values():
        for name in filter(None, names):
            monkeypatch.delenv(name, raising=False)
    tap.reset()
    yield
    tap.reset()


def write_night_config(path, data_dir, extra=""):
    """A night.toml for a scene in ``data_dir`` (file-provider primary target)."""
    path.write_text(
        f"""
[paths]
files = '{(data_dir / "synt_*.fits").as_posix()}'
work_dir = "work"

[target]
id = "1997 NC1"
positions = '{(data_dir / "positions.ecsv").as_posix()}'

[photometry]
relative_radii = {{ start = 0.8, stop = 3.5, n = 8 }}

[calibrate]
method = "broeg"

[report]
plots = false
video = false
{extra}
""",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def toy_scene(tmp_path):
    """A small synthetic night; returns ``(config_path, truth)``."""
    data = tmp_path / "data"
    truth = make_night(data, n_frames=5, n_stars=10, seed=1)
    write_positions_file(truth, data / "positions.ecsv")
    config = write_night_config(tmp_path / "night.toml", data)
    return config, truth


@pytest.fixture
def toy_night(toy_scene):
    """Just the config path (most pipeline-machinery tests need only this)."""
    return toy_scene[0]


@pytest.fixture
def work_dir(toy_night):
    return toy_night.parent / "work"
