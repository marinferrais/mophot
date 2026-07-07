"""Star subtraction end-to-end: a target crossing a field star (§12.5).

The night puts a field star exactly on the asteroid's path at mid-night.
Without subtraction the encounter frames measure star + target; with
``[subtract] enabled`` the target is measured on the difference images and
comes back clean through the whole encounter.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from mophot.cli import main
from scene import make_night, write_positions_file

# The traverse must be long enough that the encounter star enters and LEAVES
# even the widest ladder aperture (5 x FWHM): a star inside the aperture all
# night is a constant the scatter-minimizing aperture choice absorbs silently.
ENCOUNTER = 7          # frame index where the star sits on the track
N_FRAMES = 16
STEP = (2.4, 1.4)      # px/frame -> ~2.8 px/frame on the sky


def _config_text(data, work, enabled):
    return f"""
[paths]
files = '{(data / "synt_*.fits").as_posix()}'
work_dir = "{work}"

[target]
id = "1997 NC1"
positions = '{(data / "positions.ecsv").as_posix()}'

[subtract]
enabled = {"true" if enabled else "false"}
kernel_size = 11
n_stamps = 20
min_stamps = 3
min_dwell = 3

[photometry]
trail = "off"

[calibrate]
method = "broeg"

[lightcurve]
rescale_errors = false

[report]
plots = false
video = false
"""


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("subtract")
    data = tmp / "data"
    truth = make_night(
        data, n_frames=N_FRAMES, shape=(160, 160), n_stars=14, seed=7,
        target_amp=0.08, target_start=(30.0, 40.0), target_step=STEP,
        encounter_frame=float(ENCOUNTER), encounter_flux=6.0e4,
    )
    write_positions_file(truth, data / "positions.ecsv")
    return tmp, data, truth


def _run(tmp, data, name, enabled):
    config = tmp / f"{name}.toml"
    config.write_text(_config_text(data, name, enabled), encoding="utf-8")
    assert main(["run", str(config)]) == 0
    return config, tmp / name


def _rel_mag(work, truth):
    """(per-frame recovered - injected) relative mags, median-aligned on the
    frames far from the encounter (they are clean in both runs)."""
    from astropy.table import Table

    lc = Table.read(work / "lightcurves/1997_NC1.ecsv")
    mag = np.asarray(lc["mag"], dtype=float)
    resid = mag - truth.target_mag_rel()
    far = np.abs(np.arange(len(mag)) - ENCOUNTER) > 6
    return resid - np.nanmedian(resid[far]), lc


def test_contaminated_without_subtraction(night):
    tmp, data, truth = night
    _, work = _run(tmp, data, "work_plain", enabled=False)
    resid, lc = _rel_mag(work, truth)
    # the encounter star (150% of the target flux) poisons mid-night frames
    assert np.nanmin(resid[ENCOUNTER - 1:ENCOUNTER + 2]) < -0.5


def test_subtraction_rescues_the_encounter(night):
    tmp, data, truth = night
    config, work = _run(tmp, data, "work_sub", enabled=True)

    assert (work / "subtract/template.fits").exists()
    assert list((work / "subtract").glob("sub_*.fits"))

    manifest = json.loads((work / "manifest.json").read_text())
    assert manifest["subtract"]["enabled"] is True
    assert manifest["subtract"]["targets"]["1997_NC1"] is True
    assert manifest["steps"]["subtract"]["metrics"]["n_subtracted"] == N_FRAMES
    assert manifest["dwell_median"] == N_FRAMES

    from astropy.table import Table

    targets = Table.read(work / "phot/targets.ecsv")
    assert bool(np.all(targets["subtracted"]))
    assert np.isfinite(np.asarray(targets["flux_orig"], dtype=float)).all()

    resid, lc = _rel_mag(work, truth)
    ok = np.isfinite(resid)
    assert ok.sum() >= 10
    assert float(np.nanmax(np.abs(resid[ok]))) < 0.08, \
        f"worst residual {np.nanmax(np.abs(resid[ok])):.3f} mag"

    flags = [str(f) for f in lc["flags"]]
    assert not any("CONTAMINATED" in f for f in flags)


def test_disable_drops_diff_products(night):
    tmp, data, truth = night
    config = tmp / "work_sub.toml"          # reuse the enabled run's work dir
    assert main(["run", str(config), "--set", "subtract.enabled=false"]) == 0

    from astropy.table import Table

    work = tmp / "work_sub"
    frames = Table.read(work / "frames.ecsv")
    assert "file_sub" not in frames.colnames
    targets = Table.read(work / "phot/targets.ecsv")
    assert not bool(np.any(targets["subtracted"]))
    manifest = json.loads((work / "manifest.json").read_text())
    assert manifest["subtract"]["enabled"] is False


def test_parallel_subtract_matches_serial(tmp_path):
    """[subtract] n_jobs > 1 parallelises registration + subtraction over
    frames; the result must be identical to the serial run."""
    from astropy.table import Table

    data = tmp_path / "data"
    truth = make_night(data, n_frames=8, shape=(150, 150), n_stars=16, seed=13,
                       target_start=(30.0, 40.0), target_step=STEP,
                       encounter_frame=4.0, encounter_flux=6.0e4)
    write_positions_file(truth, data / "positions.ecsv")

    def run(name, n_jobs):
        cfg = tmp_path / f"{name}.toml"
        cfg.write_text(_config_text(data, name, enabled=True), encoding="utf-8")
        assert main(["run", str(cfg), "--set", f"subtract.n_jobs={n_jobs}"]) == 0
        return Table.read(tmp_path / name / "frames.ecsv", format="ascii.ecsv")

    serial = run("ser", 1)
    parallel = run("par", 2)

    assert int((np.asarray(serial["file_sub"]) != "").sum()) == 8
    assert int((np.asarray(parallel["file_sub"]) != "").sum()) == 8
    for col in ("tmpl_scale", "kernel_sum", "diff_rms", "sub_chi"):
        x = np.asarray(serial[col], dtype=float)
        y = np.asarray(parallel[col], dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        assert ok.sum() >= 6, col
        np.testing.assert_allclose(x[ok], y[ok], rtol=1e-4, atol=1e-4,
                                   err_msg=f"{col} differs serial vs parallel")


def test_drifting_field_declines(tmp_path):
    data = tmp_path / "data"
    truth = make_night(data, n_frames=8, shape=(160, 160), n_stars=20, seed=9,
                       field_drift_step=(7.0, 3.0))
    write_positions_file(truth, data / "positions.ecsv")
    config = tmp_path / "night.toml"
    config.write_text(_config_text(data, "work", enabled=True),
                      encoding="utf-8")
    assert main(["run", str(config)]) == 1
    manifest = json.loads((tmp_path / "work/manifest.json").read_text())
    assert manifest["steps"]["subtract"]["status"] == "failed"
    assert "strip-mosaic" in manifest["steps"]["subtract"]["error"]
