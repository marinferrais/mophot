"""Report step artifacts: summary, per-target diagnostics, the movie."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mophot.cli import main
from scene import make_night, write_positions_file


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("report")
    data = tmp / "data"
    truth = make_night(
        data, n_frames=8, shape=(160, 160), n_stars=14, seed=41,
        target_amp=0.10, variable_star=True,
    )
    write_positions_file(truth, data / "positions.ecsv")
    config = tmp / "night.toml"
    # subtract enabled so the movie's difference-image cutout renders too
    config.write_text(
        f"""
[paths]
files = '{(data / "synt_*.fits").as_posix()}'
work_dir = "work"

[[targets]]
id = "1997 NC1"
positions = '{(data / "positions.ecsv").as_posix()}'

[[targets]]
id = "VarStar 1"
ra = {truth.variable_radec[0]!r}
dec = {truth.variable_radec[1]!r}

[subtract]
enabled = true
kernel_size = 11
n_stamps = 20
min_stamps = 3
min_dwell = 3

[photometry]
relative_radii = {{ start = 0.8, stop = 4.0, n = 8 }}

[calibrate]
method = "broeg"

[report]
plots = true
video = true
video_fps = 4
""",
        encoding="utf-8",
    )
    assert main(["run", str(config)]) == 0
    return config, tmp / "work", truth


def test_report_artifacts(night):
    config, work, truth = night
    summary = (work / "report/summary.txt").read_text(encoding="utf-8")
    assert "report" in summary

    # night-stem named deliverables: <id>_<IAU code>_<date>_<filter>.<ext>
    for slug in ("1997_NC1", "VarStar_1"):
        pngs = list((work / "report").glob(f"{slug}_I40_*.png"))
        assert len(pngs) == 1 and pngs[0].stat().st_size > 10_000, slug

    movie = [p for p in (work / "report").glob("1997_NC1_I40_*")
             if p.suffix in (".mp4", ".gif")]
    assert movie, "no movie rendered"
    assert movie[0].stat().st_size > 10_000

    manifest = json.loads((work / "manifest.json").read_text())
    metrics = manifest["steps"]["report"]["metrics"]
    assert metrics["n_plots"] == 2
    assert "movie" in metrics


def test_plots_subcommand_rerenders(night):
    config, work, truth = night
    png = next((work / "report").glob("1997_NC1_I40_*.png"))
    before = png.stat().st_mtime_ns
    assert main(["plots", str(config)]) == 0
    assert png.stat().st_mtime_ns > before      # re-rendered (forced step)


def test_no_video_flag(night):
    config, work, truth = night

    def movies():
        return [p for p in (work / "report").glob("*")
                if p.suffix in (".mp4", ".gif")]

    for m in movies():
        m.unlink()
    assert main(["run", str(config), "--from", "report", "--no-video"]) == 0
    assert not movies()
