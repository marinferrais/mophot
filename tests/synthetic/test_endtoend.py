"""Synthetic end-to-end recovery (DESIGN.md §14, broeg mode).

Injects a moving target with a known sinusoidal lightcurve plus a variable
star (measured as a fixed bonus target), runs the full pipeline, and
asserts the recovered curves match the injection within the reported
errors — through per-frame transparency variations the ensemble must remove.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from mophot.cli import main
from scene import make_night, write_positions_file


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    data = tmp / "data"
    truth = make_night(
        data, n_frames=14, n_stars=11, seed=7,
        target_amp=0.12, target_period_frames=5.0,
        variable_star=True, variable_amp=0.10, variable_period_frames=4.0,
        transparency_amp=0.06,
    )
    write_positions_file(truth, data / "positions.ecsv")
    config = tmp / "night.toml"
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

[photometry]
relative_radii = {{ start = 0.8, stop = 4.0, n = 10 }}

[calibrate]
method = "broeg"

[lightcurve]
# the injected period (5 frames) is unrealistically fast vs the cadence, so
# the point-to-point rescale would read the signal as noise; assert against
# the a-priori error model instead
rescale_errors = false

[report]
plots = false
video = false
""",
        encoding="utf-8",
    )
    assert main(["run", str(config)]) == 0
    return tmp / "work", truth


def read_curve(work, slug):
    lc = Table.read(work / f"lightcurves/{slug}.ecsv", format="ascii.ecsv")
    good = np.array([("INVALID" not in str(f)) and ("CONTAMINATED" not in str(f))
                     for f in lc["flags"]])
    return lc, good


def centred(mag):
    return mag - np.nanmedian(mag)


def test_moving_target_recovered(night):
    work, truth = night
    lc, good = read_curve(work, "1997_NC1")
    assert good.sum() >= 12

    recovered = centred(np.asarray(lc["mag"], dtype=float)[good])
    injected = centred(truth.target_mag_rel()[good])
    resid = recovered - injected
    # the 0.06 transparency signal must be gone and the 0.24 mag p-p signal kept
    assert np.nanstd(resid) < 0.02
    assert np.ptp(recovered) == pytest.approx(np.ptp(injected), rel=0.3)
    # the a-priori error model is honest: within a factor ~3 of the residuals
    err = np.asarray(lc["err_pho"], dtype=float)[good]
    assert np.nanstd(resid) < 3 * np.nanmedian(err)
    assert np.nanmedian(err) < 3 * max(np.nanstd(resid), 1e-4)


def test_variable_star_bonus_target_recovered(night):
    work, truth = night
    lc, good = read_curve(work, "VarStar_1")
    assert good.sum() >= 12

    recovered = centred(np.asarray(lc["mag"], dtype=float)[good])
    injected = centred(truth.variable_mag_rel()[good])
    assert np.nanstd(recovered - injected) < 0.02
    assert np.ptp(recovered) == pytest.approx(np.ptp(injected), rel=0.3)


def test_variable_star_excluded_from_ensemble(night):
    work, truth = night
    comps = Table.read(work / "calib/comps.ecsv", format="ascii.ecsv")
    # the variable star sits under the fixed target's track -> near_target,
    # excluded from the ensemble by construction (§4.3)
    near = comps[np.asarray(comps["near_target"], dtype=bool)]
    assert len(near) >= 1
    d = np.hypot(np.asarray(near["ra"], float) - truth.variable_radec[0],
                 np.asarray(near["dec"], float) - truth.variable_radec[1])
    assert (d * 3600).min() < 2.0
    assert not np.asarray(near["kept"], dtype=bool).any()
    # and the kept comps exclude it
    kept = comps[np.asarray(comps["kept"], dtype=bool)]
    d_kept = np.hypot(np.asarray(kept["ra"], float) - truth.variable_radec[0],
                      np.asarray(kept["dec"], float) - truth.variable_radec[1])
    assert (d_kept * 3600 > 5).all()


def test_track_matches_truth(night):
    work, truth = night
    track = Table.read(work / "track.ecsv", format="ascii.ecsv")
    moving = track[track["target"] == "1997_NC1"]
    assert len(moving) == 14
    dx = np.asarray(moving["x"], float) - truth.target_xy[:, 0]
    dy = np.asarray(moving["y"], float) - truth.target_xy[:, 1]
    assert np.hypot(dx, dy).max() < 0.2          # file provider, same WCS
    fixed = track[track["target"] == "VarStar_1"]
    assert np.hypot(
        np.asarray(fixed["x"], float) - truth.star_xy[0, 0],
        np.asarray(fixed["y"], float) - truth.star_xy[0, 1],
    ).max() < 0.2
    assert bool(np.all(moving["in_fov"]))


def test_forced_photometry_matches_injection(night):
    work, truth = night
    targets = Table.read(work / "phot/targets.ecsv", format="ascii.ecsv")
    rows = targets[targets["target"] == "1997_NC1"]
    # widest aperture (index 9, 4 FWHM) captures ~all the injected flux
    measured = np.asarray(rows["flux_9"], dtype=float)
    injected = truth.target_flux * truth.transparency
    assert measured == pytest.approx(injected, rel=0.05)
