"""Selfcal gives every aperture a zero point, through aperture corrections.

The ubercal ties the frames together at the reference aperture. A star in a
smaller aperture loses a share of its light that grows with the seeing; the
calibrate step measures that share frame by frame on the network's stars,
so the target can be reported in any aperture. On this night the seeing
swings by +-35% and a fixed 1.5" aperture loses 20 to 70% of a star's
light: the curve pinned there must still follow the injected one. Before
the corrections, only the reference aperture had a zero point and pinning
another one crashed the lightcurve step.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from mophot.cli import main
from scene import make_night, write_positions_file

LADDER = [1.5, 2.5, 4.0, 6.0, 9.0]    # arcsec = px (the scene is 1"/px)
REF = 2                               # the middle rung
FWHM, SEEING_AMP, N_FRAMES = 3.0, 0.35, 14


def _config(data, work, force):
    return f"""
[paths]
files = '{(data / "synt_*.fits").as_posix()}'
work_dir = "{work}"

[target]
id = "1997 NC1"
positions = '{(data / "positions.ecsv").as_posix()}'

[photometry]
trail = "off"
fixed_aperture_arcsec = {LADDER}

[calibrate]
method = "selfcal"

[lightcurve]
rescale_errors = false
red_noise = false
{f"aperture_arcsec = {force}" if force else ""}

[report]
plots = false
video = false
"""


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("selfcal_apertures")
    data = tmp / "data"
    truth = make_night(
        data, n_frames=N_FRAMES, shape=(160, 160), n_stars=24, seed=23,
        fwhm_px=FWHM, seeing_amp=SEEING_AMP, target_flux=1.5e5,
        target_amp=0.10, target_period_frames=4.0,
        target_start=(40.0, 50.0), target_step=(1.4, 0.8),
    )
    write_positions_file(truth, data / "positions.ecsv")
    return tmp, data, truth


def _run(tmp, data, name, force=None):
    config = tmp / f"{name}.toml"
    config.write_text(_config(data, name, force), encoding="utf-8")
    assert main(["run", str(config)]) == 0
    lc = Table.read(tmp / name / "lightcurves/1997_NC1.ecsv", format="ascii.ecsv")
    with np.load(tmp / name / "calib/matrix.npz") as npz:
        zp = npz["zp"]
    phot = Table.read(tmp / name / "phot/targets.ecsv", format="ascii.ecsv")
    m_tgt = -2.5 * np.log10(np.array([np.asarray(phot[f"flux_{a}"], dtype=float)
                                      for a in range(len(LADDER))]))
    return lc, zp, m_tgt


def _residual(lc, truth):
    good = np.asarray(lc["flag_bits"], dtype=int) & 3 == 0
    got = np.asarray(lc["mag"], dtype=float)[good]
    want = truth.target_mag_rel()[good]
    return good, (got - np.median(got)) - (want - np.median(want))


def test_every_aperture_gets_the_seeing_correction(night):
    tmp, data, truth = night
    lc, zp, m_tgt = _run(tmp, data, "free")
    assert np.isfinite(zp).all()
    # zp[a] - zp[ref], measured on the stars, is the light the (point-like)
    # target loses between the two apertures; the 1.5 px rung is the most
    # sensitive to where the centre falls in its pixel
    loss = m_tgt[REF] - m_tgt
    assert zp[0] - zp[REF] == pytest.approx(loss[0], abs=0.035)
    assert zp[1:] - zp[REF] == pytest.approx(loss[1:], abs=0.01)
    # ... and it follows the seeing
    sigma = FWHM / 2.355 * (1.0 + SEEING_AMP * np.sin(
        2 * np.pi * np.arange(N_FRAMES) / (N_FRAMES - 1)))
    frac = 1.0 - np.exp(-LADDER[0] ** 2 / (2 * sigma ** 2))
    assert np.ptp(zp[0] - zp[REF]) > 0.5
    assert np.corrcoef(zp[0] - zp[REF], np.log10(frac))[0, 1] > 0.99

    good, resid = _residual(lc, truth)
    assert good.sum() >= N_FRAMES - 2
    assert float(np.std(resid)) < 0.02


def test_a_pinned_small_aperture_follows_the_curve(night):
    tmp, data, truth = night
    lc, _, _ = _run(tmp, data, "pinned", force=LADDER[0])
    assert lc.meta["best_aperture"] == 0
    assert np.asarray(lc["aperture_px"], dtype=float) == pytest.approx(LADDER[0])
    good, resid = _residual(lc, truth)
    assert good.sum() >= N_FRAMES - 2
    assert float(np.std(resid)) < 0.03
    # the aperture correction's error is part of the point's error
    err = np.asarray(lc["err_pho"], dtype=float)[good]
    zp_err = np.asarray(lc["zp_err"], dtype=float)[good]
    assert (zp_err > 0).all() and (err >= zp_err).all()
