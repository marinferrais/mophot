"""A drifting night with a gap longer than the field takes to cross the
detector: the self-calibration network falls apart into two pieces that
share no star, and nothing in the data ties their levels together:
``selfcal`` keeps the largest piece, ``selfcal_zp`` puts each on the catalog
level.

The field drifts 20 px per frame across a 140 px detector; frames 6-11 are
removed, so the field jumps 140 px between frames 5 and 12.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.table import Table

import mophot.steps.calibrate as calibrate_step
from mophot.cli import main
from scene import make_night, scene_catalog, write_positions_file

ZP_TRUE = 25.0
DRIFT = (20.0, 0.0)
GAP = range(6, 12)


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("selfcal_gap")
    data = tmp / "data"
    truth = make_night(
        data, n_frames=16, n_stars=45, shape=(140, 140), seed=33,
        target_amp=0.12, target_period_frames=5.0,
        target_start=(70.0, 70.0), target_step=(-DRIFT[0], -DRIFT[1]),
        field_drift_step=DRIFT, transparency_amp=0.05,
    )
    write_positions_file(truth, data / "positions.ecsv")
    frames = sorted(data.glob("synt_*.fits"))
    for i in GAP:
        frames[i].unlink()
    kept = np.array([i for i in range(16) if i not in GAP])
    config = tmp / "night.toml"
    config.write_text(
        f"""
[paths]
files = '{(data / "synt_*.fits").as_posix()}'
work_dir = "work"

[target]
id = "1997 NC1"
positions = '{(data / "positions.ecsv").as_posix()}'

[ingest]
min_stars = 4

[photometry]
relative_radii = {{ start = 0.8, stop = 4.0, n = 10 }}

[calibrate]
method = "selfcal"

[lightcurve]
rescale_errors = false

[report]
plots = false
video = false
""",
        encoding="utf-8",
    )
    return config, tmp / "work", truth, kept


def test_selfcal_keeps_the_largest_piece(night):
    config, work, truth, kept = night
    assert main(["run", str(config)]) == 0
    metrics = json.loads((work / "manifest.json").read_text())["steps"]["calibrate"]["metrics"]
    assert metrics["regime"] == "drifting"
    assert metrics["network_pieces"] == 2
    assert metrics["frames_dropped"] == 4             # frames 12-15
    assert "falls apart into 2 pieces" in (work / "mophot.log").read_text()

    lc = Table.read(work / "lightcurves/1997_NC1.ecsv", format="ascii.ecsv")
    mag = np.asarray(lc["mag"], dtype=float)
    assert np.isnan(mag[6:]).all()                    # the dropped piece
    first = np.isfinite(mag[:6])
    assert first.sum() >= 5
    injected = truth.target_mag_rel()[kept][:6][first]
    recovered = mag[:6][first]
    assert np.std((recovered - recovered.mean()) - (injected - injected.mean())) < 0.03


def test_selfcal_zp_anchors_each_piece(night, monkeypatch):
    """With a catalog, each piece gets its own level: nothing is dropped and
    the curve has no jump across the gap."""
    config, work, truth, kept = night
    monkeypatch.setattr(calibrate_step, "_fetch_catalog",
                        lambda ctx, per_frame, band: scene_catalog(truth, ZP_TRUE))
    assert main(["run", str(config), "--set", "calibrate.method=selfcal_zp"]) == 0
    metrics = json.loads((work / "manifest.json").read_text())["steps"]["calibrate"]["metrics"]
    assert metrics["network_pieces"] == 2
    assert metrics["frames_dropped"] == 0
    assert "each is put on the" in (work / "mophot.log").read_text()

    lc = Table.read(work / "lightcurves/1997_NC1.ecsv", format="ascii.ecsv")
    mag = np.asarray(lc["mag"], dtype=float)
    good = np.isfinite(mag) & (np.asarray(lc["flag_bits"], dtype=int) & 3 == 0)
    assert good[:6].sum() >= 5 and good[6:].sum() >= 3
    resid = mag[good] - truth.target_mag_abs(ZP_TRUE)[kept][good]
    assert float(np.median(resid)) == pytest.approx(0.0, abs=0.03)
    assert float(np.std(resid)) < 0.03
    # each piece has its own level and error
    err_abs = np.asarray(lc["err_abs"], dtype=float)
    assert np.isfinite(err_abs[good]).all()
