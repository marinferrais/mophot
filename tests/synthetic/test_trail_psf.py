"""Matched-filter trail photometry end-to-end (DESIGN.md §12.2, phase 1).

A faint fast mover leaves a real trail (rendered as PSF sub-steps over the
open-shutter motion). The capsule integrates the whole stadium of sky; the
matched filter weights pixels by the trail model, so its lightcurve must
come back measurably tighter — and on the same photometric system, tied to
the aperture ladder by the per-frame point-source corrections.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from mophot.cli import main
from scene import make_night, write_positions_file

N_FRAMES = 16


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("trailpsf")
    data = tmp / "data"
    truth = make_night(
        data, n_frames=N_FRAMES, shape=(280, 280), n_stars=22, seed=29,
        target_flux=5.0e3, target_amp=0.0,           # faint, flat truth
        target_start=(30.0, 35.0), target_step=(12.0, 7.0),
        exptime=165.0, cadence_s=180.0,               # trail ~12.7 px ~ 5.3 FWHM
        trail_substeps=25,
    )
    write_positions_file(truth, data / "positions.ecsv")
    config = tmp / "night.toml"
    config.write_text(f"""
[paths]
files = '{(data / "synt_*.fits").as_posix()}'
work_dir = "work"

[target]
id = "1997 NC1"
positions = '{(data / "positions.ecsv").as_posix()}'

[photometry]
trail = "on"

[calibrate]
method = "broeg"

[lightcurve]
rescale_errors = false
red_noise = false

[report]
plots = false
video = false
""", encoding="utf-8")
    assert main(["run", str(config)]) == 0
    return config, tmp / "work", truth


def _curve(work):
    return Table.read(work / "lightcurves/1997_NC1.ecsv", format="ascii.ecsv")


def test_matched_filter_measurements_exist(night):
    config, work, truth = night
    targets = Table.read(work / "phot/targets.ecsv", format="ascii.ecsv")
    fmf = np.asarray(targets["flux_mf"], dtype=float)
    assert np.isfinite(fmf).all()                     # every frame fitted
    # the model flux is the TOTAL flux: consistent with the injection
    # through the (known) transparency variations
    med = np.nanmedian(fmf / truth.target_flux)
    assert med == pytest.approx(1.0, abs=0.05)
    # clean fits, no systematic trail offset (ephemeris is exact here)
    assert np.nanmedian(np.asarray(targets["mf_chi"], dtype=float)) < 1.5
    assert abs(np.nanmedian(np.asarray(targets["mf_dalong"], float))) < 0.3
    assert abs(np.nanmedian(np.asarray(targets["mf_dcross"], float))) < 0.3


def test_trail_psf_beats_the_capsule(night):
    config, work, truth = night
    ap = _curve(work)
    assert ap.meta["flux_model"] == "aperture"

    assert main(["run", str(config), "--set", "lightcurve.flux_model=trail_psf",
                 "--from", "lightcurve"]) == 0
    mf = _curve(work)
    assert mf.meta["flux_model"] == "trail_psf"
    assert mf.meta["n_mf_points"] == N_FRAMES

    # both recover the (flat) injected curve...
    for lc in (ap, mf):
        mag = np.asarray(lc["mag"], dtype=float)
        resid = mag[np.isfinite(mag)] - truth.target_mag_rel()[np.isfinite(mag)]
        assert np.nanstd(resid) < 0.05
    # ...but the matched filter is measurably tighter: this is the SNR gain
    # the §12.2 design promises for a ~5 FWHM trail
    assert mf.meta["scatter_mmag"] < 0.85 * ap.meta["scatter_mmag"], \
        (mf.meta["scatter_mmag"], ap.meta["scatter_mmag"])
    # reported errors stay honest (with frozen seeing the scatter-minimiser's
    # tiny cap is itself a crude matched filter, so the a-priori errors are
    # comparable even where the realised scatter favours the model fit)
    assert (np.nanmedian(np.asarray(mf["err_pho"], float))
            < 1.05 * np.nanmedian(np.asarray(ap["err_pho"], float)))
