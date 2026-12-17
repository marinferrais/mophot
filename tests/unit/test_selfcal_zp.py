"""selfcal_zp: the self-calibrated shape on the catalog level, and its check.

The calibrate step hands the solver zero points that already carry each
frame's catalog level (``zp``), the level's error per frame
(``zp_anchor_err``), and the frame-by-frame catalog zero points to check
against (``zp_catalog``).
"""

from __future__ import annotations

import numpy as np
import pytest

from mophot.solvers.base import Bundle
from mophot.solvers.selfcal import solve_anchored, zp_check_sigma, zp_disagree

N_TIME, REF = 30, 1
FRAC = np.array([0.7, 1.0, 1.0])        # light inside each aperture
LEVEL = 25.0                            # catalog level of the first piece


def _bundle(rng, piece_levels=(LEVEL,), cat_offsets=None):
    t = np.arange(N_TIME)
    transparency = 0.2 * np.sin(t / 4.0)
    rotation = 0.15 * np.sin(2 * np.pi * t / 11.0)
    m_tgt = (16.0 - LEVEL + transparency + rotation)[None, :] \
        - 2.5 * np.log10(FRAC)[:, None]
    flux = 10 ** (-0.4 * m_tgt)
    piece = np.minimum(t * len(piece_levels) // N_TIME, len(piece_levels) - 1)
    level = np.asarray(piece_levels, dtype=float)[piece]
    # what calibrate stores: corr[a] - ZP_frame + C
    zp = (level - transparency)[None, :] + 2.5 * np.log10(FRAC)[:, None]
    zp_cat = zp + rng.normal(0.0, 0.006, zp.shape)
    if cat_offsets is not None:
        zp_cat = zp_cat + np.asarray(cat_offsets, dtype=float)[None, :]
    ones = np.ones(N_TIME)
    return Bundle(
        jd=2461000.5 + t / 100.0, fwhm=3.0 * ones, airmass=1.2 * ones,
        exptime=60.0 * ones,
        radii_px=np.array([2.0, 4.0, 8.0])[:, None] * ones[None, :], ref_ap=REF,
        comp_flux=np.empty((3, 0, N_TIME)), comp_sky=np.empty((0, N_TIME)),
        tgt_flux=flux, tgt_err=0.001 * flux, tgt_sky=ones,
        valid=np.ones(N_TIME, bool), contaminated=np.zeros(N_TIME, bool),
        zp=zp, zp_err=np.full((3, N_TIME), 0.002), color_coeff=np.zeros(3),
        target_color=float("nan"), scint=np.zeros(N_TIME), params=None,
        forced_ap=0,
        zp_anchor=level, zp_anchor_err=np.where(piece == 0, 0.004, 0.009),
        zp_catalog=zp_cat, zp_catalog_err=np.full((3, N_TIME), 0.02),
        n_catalog=np.full(N_TIME, 10),
    ), rotation


def test_the_curve_is_on_the_catalog_level():
    b, rotation = _bundle(np.random.default_rng(1))
    curve = solve_anchored(b)
    assert curve.best_ap == 0 and curve.calibrated
    assert curve.mag == pytest.approx(16.0 + rotation, abs=1e-9)
    assert curve.err_abs == pytest.approx(np.full(N_TIME, 0.004))
    assert curve.err_pho == pytest.approx(np.hypot(0.001 * 1.0857, 0.002), rel=1e-3)
    assert curve.extras["zp_single"] == LEVEL
    assert curve.extras["zp_single_err"] == 0.004
    assert not curve.extras["zp_disagree"].any()


def test_the_largest_piece_gives_the_single_level():
    b, _ = _bundle(np.random.default_rng(2), piece_levels=(24.6, LEVEL, LEVEL))
    curve = solve_anchored(b)
    assert curve.extras["zp_single"] == LEVEL
    assert curve.extras["zp_single_err"] == 0.009
    assert curve.err_abs[:10] == pytest.approx(0.004)


def test_frames_where_the_catalog_disagrees_are_flagged():
    offsets = np.zeros(N_TIME)
    offsets[[7, 21]] = [0.08, -0.12]             # a cloud, an odd star
    b, _ = _bundle(np.random.default_rng(3), cat_offsets=offsets)
    curve = solve_anchored(b)
    assert np.flatnonzero(curve.extras["zp_disagree"]).tolist() == [7, 21]
    assert curve.extras["zp_check"][7] == pytest.approx(0.08, abs=0.03)


def test_zp_check_sigma_is_the_error_of_the_catalog_mean():
    sig = zp_check_sigma(np.array([0.02, 0.02, 0.02]), np.array([4, 16, 0]),
                         np.array([0.0, np.nan, 0.003]))
    assert sig[:2] == pytest.approx([0.01, 0.005])
    assert np.isnan(sig[2])                        # no catalog star, no check


def test_zp_disagree_measures_from_the_night_median():
    check = np.array([0.05, 0.051, 0.049, 0.05, 0.10, np.nan])
    sigma = np.full(6, 0.005)
    assert zp_disagree(check, sigma).tolist() == [False] * 4 + [True, False]
