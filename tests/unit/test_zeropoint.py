"""ZP fits on synthetic star sets (DESIGN.md §14)."""

from __future__ import annotations

import numpy as np
import pytest

from mophot.calib.zeropoint import fit_zeropoint, instrumental_mag, sigma_clip_mask


def synthetic_stars(rng, n=40, zp=25.3, sigma=0.02):
    m_cat = rng.uniform(13.0, 17.0, n)
    err = np.full(n, sigma)
    m_inst = m_cat - zp + rng.normal(0, sigma, n)
    return m_inst, err, m_cat, err


def test_recovers_known_zeropoint():
    rng = np.random.default_rng(10)
    m_inst, si, m_cat, sc = synthetic_stars(rng, zp=25.3)
    zp, zp_err, n = fit_zeropoint(m_inst, si, m_cat, sc)
    assert zp == pytest.approx(25.3, abs=0.02)
    assert n == 40
    # conservative error: at least the mean per-star sigma
    assert zp_err >= 0.02 * np.sqrt(2) * 0.7


def test_outliers_are_rejected_largest_first():
    rng = np.random.default_rng(11)
    m_inst, si, m_cat, sc = synthetic_stars(rng, n=30, zp=24.0)
    # three gross outliers: a variable, a blend, a galaxy
    m_inst[0] += 1.5
    m_inst[1] -= 0.8
    m_inst[2] += 0.5
    zp, zp_err, n = fit_zeropoint(m_inst, si, m_cat, sc)
    assert zp == pytest.approx(24.0, abs=0.03)
    assert n == 27


def test_rejection_floor_is_respected():
    rng = np.random.default_rng(12)
    m_inst, si, m_cat, sc = synthetic_stars(rng, n=20, zp=25.0)
    m_inst[:10] += rng.uniform(0.5, 2.0, 10)      # half the stars are junk
    zp, zp_err, n = fit_zeropoint(m_inst, si, m_cat, sc, min_frac=0.5)
    assert n >= 10                                 # never below min_frac


def test_impossible_calibration():
    zp, zp_err, n = fit_zeropoint([10.0, 11.0], [0.02, 0.02],
                                  [20.0, 21.0], [0.02, 0.02], min_stars=3)
    assert np.isnan(zp) and np.isnan(zp_err) and n == 0
    # NaNs and zero-sigma stars do not count as usable
    zp, _, n = fit_zeropoint([10.0, np.nan, 11.0], [0.02, 0.02, 0.0],
                             [20.0, 21.0, 21.0], [0.02, 0.02, 0.02])
    assert np.isnan(zp) and n == 0


def test_sigma_clip_mask_matches_fit_selection():
    rng = np.random.default_rng(13)
    m_inst, si, m_cat, sc = synthetic_stars(rng, n=50, zp=25.0)
    m_inst[5] += 2.0
    zeta = m_cat - m_inst
    sigma = np.hypot(si, sc)
    good, n = sigma_clip_mask(zeta, sigma, np.ones(50, bool))
    assert not good[5]
    assert n >= 47          # the injected outlier plus at most a couple of ~3-sigma stars
    assert n == int(good.sum())
    # too few valid stars -> empty mask
    good, n = sigma_clip_mask(zeta[:2], sigma[:2], np.ones(2, bool))
    assert n == 0 and not good.any()


def test_instrumental_mag():
    m = instrumental_mag([100.0, 0.0, -5.0, np.nan])
    assert m[0] == pytest.approx(-5.0)
    assert np.isnan(m[1]) and np.isnan(m[2]) and np.isnan(m[3])
