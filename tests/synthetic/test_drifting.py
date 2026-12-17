"""The drifting-field regime: detect-mode zeropoint and chained selfcal.

Non-sidereal tracking on the target: the WCS reference pixel walks across
the detector, stars sweep through the field (leaving/entering), the target
stays put in pixels. A fixed comp list cannot survive, so calibrate must
switch to per-frame catalog matching (zeropoint) or detection chaining
(selfcal) — and broeg must refuse loudly.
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
DRIFT = (7.0, 3.0)             # px/frame; 77x33 px over the night (FOV 140)


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("drift")
    data = tmp / "data"
    truth = make_night(
        data, n_frames=12, n_stars=18, shape=(140, 140), seed=21,
        target_amp=0.12, target_period_frames=5.0,
        target_start=(70.0, 70.0), target_step=(-DRIFT[0], -DRIFT[1]),
        field_drift_step=DRIFT, transparency_amp=0.05,
    )
    write_positions_file(truth, data / "positions.ecsv")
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
method = "zeropoint"

[lightcurve]
rescale_errors = false

[report]
plots = false
video = false
""",
        encoding="utf-8",
    )
    return config, tmp / "work", truth


def read_curve(work, slug="1997_NC1"):
    lc = Table.read(work / f"lightcurves/{slug}.ecsv", format="ascii.ecsv")
    good = (np.asarray(lc["flag_bits"], dtype=int) & 3 == 0) \
        & np.isfinite(np.asarray(lc["mag"], dtype=float))
    return lc, good


def test_zeropoint_detect_mode(night, monkeypatch):
    config, work, truth = night
    monkeypatch.setattr(calibrate_step, "_fetch_catalog",
                        lambda ctx, per_frame, band: scene_catalog(truth, ZP_TRUE))
    assert main(["run", str(config)]) == 0

    manifest = json.loads((work / "manifest.json").read_text())
    assert manifest["steps"]["calibrate"]["metrics"]["regime"] == "drifting"
    assert manifest["field_drift_px"] > 35        # the trigger

    lc, good = read_curve(work)
    assert good.sum() >= 9
    recovered = np.asarray(lc["mag"], dtype=float)[good]
    injected = truth.target_mag_abs(ZP_TRUE)[good]
    assert float(np.median(recovered - injected)) == pytest.approx(0.0, abs=0.03)
    assert float(np.std(recovered - injected)) < 0.03
    assert lc.meta["control_kind"] == "catalog"


def test_selfcal_chained_mode(night, monkeypatch):
    config, work, truth = night
    assert main(["run", str(config), "--set", "calibrate.method=selfcal",
                 "--from", "calibrate"]) == 0

    manifest = json.loads((work / "manifest.json").read_text())
    assert manifest["steps"]["calibrate"]["metrics"]["regime"] == "drifting"

    lc, good = read_curve(work)
    assert good.sum() >= 9
    recovered = np.asarray(lc["mag"], dtype=float)[good]
    injected = truth.target_mag_rel()[good]
    recovered -= np.median(recovered)
    injected -= np.median(injected)
    assert float(np.std(recovered - injected)) < 0.03
    # the chained comps census exists
    comps = Table.read(work / "calib/comps.ecsv", format="ascii.ecsv")
    assert len(comps) >= 8



def test_selfcal_zp_chained_mode(night, monkeypatch):
    config, work, truth = night
    monkeypatch.setattr(calibrate_step, "_fetch_catalog",
                        lambda ctx, per_frame, band: scene_catalog(truth, ZP_TRUE))
    assert main(["run", str(config), "--set", "calibrate.method=selfcal_zp",
                 "--from", "calibrate"]) == 0
    metrics = json.loads((work / "manifest.json").read_text())["steps"]["calibrate"]["metrics"]
    assert metrics["regime"] == "drifting"
    assert metrics["anchor_stars"] >= 8               # chained stars in the catalog
    assert metrics["zp_anchor_err"] < 0.01

    lc, good = read_curve(work)
    assert good.sum() >= 9
    recovered = np.asarray(lc["mag"], dtype=float)[good]
    injected = truth.target_mag_abs(ZP_TRUE)[good]
    assert float(np.median(recovered - injected)) == pytest.approx(0.0, abs=0.03)
    assert float(np.std(recovered - injected)) < 0.03
    assert lc.meta["control_kind"] == "catalog"
    assert abs(lc.meta["zp_check_median_mmag"]) < 20
    assert lc.meta["zp_check_n_disagree"] == 0
    comps = Table.read(work / "calib/comps.ecsv", format="ascii.ecsv")
    assert np.isfinite(np.asarray(comps["cat_mag"], dtype=float)).sum() >= 8


def test_broeg_refuses_a_drifting_field(night):
    config, work, truth = night
    assert main(["run", str(config), "--set", "calibrate.method=broeg",
                 "--from", "calibrate"]) == 1
    manifest = json.loads((work / "manifest.json").read_text())
    assert manifest["steps"]["calibrate"]["status"] == "failed"
    assert "drifts" in manifest["steps"]["calibrate"]["error"]
